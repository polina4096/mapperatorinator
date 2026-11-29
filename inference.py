import logging
import multiprocessing
import sys
import threading

import utils.excepthook  # noqa
import os.path
import uuid
from functools import reduce
from pathlib import Path
import random

import hydra
import torch
from accelerate.utils import set_seed
from omegaconf import OmegaConf, DictConfig
from slider import Beatmap
from transformers.utils import cached_file, is_flash_attn_2_available
from importlib import metadata
from packaging.version import Version

import osu_diffusion
from utils import routed_pickle
from config import InferenceConfig
from diffusion_pipeline import DiffisionPipeline
from osuT5.osuT5.config import TrainConfig
from osuT5.osuT5.dataset.data_utils import events_of_type, TIMING_TYPES, merge_events, load_audio_file
from osuT5.osuT5.inference import Preprocessor, Processor, Postprocessor, BeatmapConfig, GenerationConfig, \
    generation_config_from_beatmap, beatmap_config_from_beatmap, background_line
from osuT5.osuT5.inference.server import InferenceClient
from osuT5.osuT5.inference.super_timing_generator import SuperTimingGenerator
from osuT5.osuT5.model import Mapperatorinator
from osuT5.osuT5.tokenizer import ContextType
from osuT5.osuT5.utils import load_model_loaders, resolve_compatible_lora_path, resolve_model_checkpoint_path, get_model_checkpoint_subfolder
from osu_diffusion import DiT_models
from osu_diffusion.config import DiffusionTrainConfig


def get_default_logger():
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter('%(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def assert_package_version(package_name: str, required_version: str):
    required_version = Version(required_version)
    try:
        installed_version = Version(metadata.version(package_name))
    except metadata.PackageNotFoundError as e:
        raise RuntimeError(
            f"Missing dependency: '{package_name}' is not installed. "
            "Please install requirements.txt."
        ) from e

    assert installed_version >= required_version, (
        f"{package_name}>={required_version} is required, but {installed_version} is installed. "
        f"Please install requirements.txt."
    )


def assert_package_versions():
    assert_package_version("transformers", "4.57.3")


def setup_inference_environment(seed: int):
    assert_package_versions()
    multiprocessing.set_start_method('spawn', force=True)
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision('high')
    set_seed(seed)


def _cuda_native_bf16() -> bool:
    """Whether the current CUDA device supports bf16 natively (not emulated).

    Works on both NVIDIA (compute capability >= 8.0) and ROCm builds, unlike a
    raw compute-capability check whose numbering is NVIDIA-specific.
    """
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # torch < 2.3 has no emulation flag (and no emulation)
        return torch.cuda.is_bf16_supported()


def compile_device_and_seed(args: InferenceConfig, verbose=True):
    message = None
    if args.device == "auto":
        if torch.cuda.is_available():
            message = "Using CUDA for inference (auto-selected)."
            args.device = "cuda"
        elif torch.mps.is_available():
            message = "Using MPS for inference (auto-selected)."
            args.device = "mps"
        else:
            message = "Using CPU for inference (auto-selected fallback)."
            args.device = "cpu"
    elif args.device != "cpu":
        if args.device == "cuda":
            if not torch.cuda.is_available():
                message = "CUDA is not available. Falling back to CPU."
                args.device = "cpu"
        elif args.device == "mps":
            if not torch.mps.is_available():
                message = "MPS is not available. Falling back to CPU."
                args.device = "cpu"
        else:
            message = f"Requested device '{args.device}' not available. Falling back to CPU."
            args.device = "cpu"

    if verbose and message is not None:
        print(message)

    # Resolve precision against the device. bf16 is the default, but low
    # precision only helps on CUDA, and native bf16 needs hardware support
    # (Ampere or newer on NVIDIA); emulated bf16 on older GPUs is slower than
    # fp32. Fall back to fp32 there rather than risk fp16 numerics.
    message = None
    if args.precision in ("bf16", "fp16") and args.device != "cuda":
        message = f"{args.precision} precision requires CUDA; using fp32 on '{args.device}'."
        args.precision = "fp32"
    elif args.precision == "bf16" and args.device == "cuda" and not _cuda_native_bf16():
        message = ("GPU does not natively support bf16; falling back to fp32. "
                   "Set precision=fp16 manually if your GPU has fast fp16.")
        args.precision = "fp32"

    if verbose and message is not None:
        print(message)

    # The fast decoder loop uses CUDA graphs, which need a CUDA device. On CUDA
    # devices where graph capture fails at runtime (e.g. some ROCm setups) it
    # falls back to the stock generate loop on its own.
    if args.fast_decoder_loop and args.device != "cuda":
        if verbose:
            print(f"fast_decoder_loop requires CUDA; disabling on '{args.device}'.")
        args.fast_decoder_loop = False

    # The tree decoder supersedes the fast decoder loop on CUDA.
    if args.tree_decoder and (args.device != "cuda" or args.use_server):
        args.tree_decoder = False
    elif args.tree_decoder:
        if args.tree_precision == "auto":
            # Half precision pays where the GPU has tensor cores (RTX 20 series and newer). On the
            # GTX 16 series it means half precision storage for what a decode step reads, with the
            # arithmetic in fp32 (see TreeDecoder.mixed).
            args.tree_precision = "fp16" if torch.cuda.get_device_capability(0) >= (7, 0) else "fp32"
        if verbose:
            mode = args.tree_precision
            if mode == "fp16":
                from osuT5.osuT5.inference.tree_decode import _has_tensor_cores
                if not _has_tensor_cores(torch.device("cuda", 0)):
                    mode = "fp16 storage, fp32 arithmetic"
            print(f"Using the tree decoder ({mode}) for the encoder and decode loop."
                  + (" Set tree_precision=fp32 for output identical to the stock loop." if args.tree_precision != "fp32" else ""))

    # The MLX backend is the Apple-silicon counterpart of the fast decoder loop.
    if args.mlx:
        from osuT5.osuT5.inference.mlx_decode import MLX_AVAILABLE
        if args.device != "mps" or not MLX_AVAILABLE:
            args.mlx = False
        elif verbose:
            print(f"Using the MLX backend ({args.mlx_precision}) for the encoder and decode loop.")

    message = None
    if args.attn_implementation == "auto":
        if args.precision in ("bf16", "fp16") and args.device == "cuda" and is_flash_attn_2_available():
            message = "Using Flash Attention for attention (auto-selected)."
            args.attn_implementation = "flash_attention_2"
        else:
            message = "Using SDPA for attention (auto-selected)."
            args.attn_implementation = "sdpa"
    elif args.attn_implementation == "flash_attention_2":
        if not is_flash_attn_2_available():
            message = "Flash Attention is not available. Falling back to SDPA."
            args.attn_implementation = "sdpa"
        elif args.precision not in ("bf16", "fp16") or args.device != "cuda":
            message = "Flash Attention requires bf16/fp16 precision and CUDA device. Falling back to SDPA."
            args.attn_implementation = "sdpa"

    if verbose and message is not None:
        print(message)

    if args.seed is None:
        args.seed = random.randint(0, 2 ** 16)
        if verbose:
            print(f"Random seed: {args.seed}")


def compile_paths(args: InferenceConfig):
    # Convert paths to Path objects for easier manipulation
    beatmap_path = Path(args.beatmap_path) if args.beatmap_path else None
    output_path = Path(args.output_path) if args.output_path else None
    audio_path = Path(args.audio_path) if args.audio_path else None

    # Case 1: Beatmap path is provided - autofill audio and output
    if beatmap_path:
        if not beatmap_path.exists():
            raise ValueError(f"Beatmap file not found: {beatmap_path}")
        elif not beatmap_path.suffix.lower() == '.osu':
            raise ValueError(f"Beatmap file must have .osu extension: {beatmap_path}")

        try:
            beatmap = Beatmap.from_path(beatmap_path)

            # Autofill audio path if empty
            if not audio_path and beatmap.audio_filename:
                audio_path = beatmap_path.parent / beatmap.audio_filename

            # Autofill output path if empty
            if not output_path:
                output_path = beatmap_path.parent

        except Exception as e:
            raise ValueError(f"Error reading beatmap file: {e}")

    # Case 2: Audio path is provided but no output path - autofill output
    elif audio_path and audio_path.exists() and not output_path:
        output_path = audio_path.parent

    # Validate all paths
    valid_audio_extensions = {'.mp3', '.wav', '.ogg', '.m4a', '.flac'}
    if not audio_path:
        raise ValueError("Audio file path is required.")
    elif not audio_path.exists():
        raise ValueError(f"Audio file not found: {audio_path}")
    elif audio_path.suffix.lower() not in valid_audio_extensions:
        raise ValueError(
            f"Audio file must have one of the following extensions: {', '.join(valid_audio_extensions)}: {audio_path}")

    # Update args
    args.audio_path = str(audio_path) if audio_path else ""
    args.output_path = str(output_path) if output_path else ""
    args.beatmap_path = str(beatmap_path) if beatmap_path else ""


def compile_args_from_beatmap(args: InferenceConfig, verbose=True):
    beatmap_path = Path(args.beatmap_path)
    beatmap = Beatmap.from_path(beatmap_path)

    if beatmap.mode not in args.train.data.gamemodes and (any(
            c in [ContextType.MAP, ContextType.GD, ContextType.NO_HS] for c in args.in_context) or args.add_to_beatmap):
        raise ValueError(
            f"Reference beatmap mode {beatmap.mode} is not supported by the model. Supported modes: {args.train.data.gamemodes}")

    if verbose:
        print(f"Using metadata from beatmap: {beatmap.display_name}")
    generation_config = generation_config_from_beatmap(beatmap, beatmap_path)
    beatmap_config = beatmap_config_from_beatmap(beatmap)

    beatmap_args = {
        "gamemode": generation_config.gamemode,
        "beatmap_id": generation_config.beatmap_id,
        "difficulty": generation_config.difficulty,
        "mapper_id": generation_config.mapper_id,
        "descriptors": generation_config.descriptors,
        "hp_drain_rate": generation_config.hp_drain_rate,
        "circle_size": generation_config.circle_size,
        "overall_difficulty": generation_config.overall_difficulty,
        "approach_rate": generation_config.approach_rate,
        "slider_multiplier": generation_config.slider_multiplier,
        "slider_tick_rate": generation_config.slider_tick_rate,
        "hitsounded": generation_config.hitsounded,
        "keycount": generation_config.keycount,
        "hold_note_ratio": generation_config.hold_note_ratio,
        "scroll_speed_ratio": generation_config.scroll_speed_ratio,
        "bpm": beatmap_config.bpm,
        "offset": beatmap_config.offset,
        "title": beatmap_config.title,
        "title_unicode": beatmap_config.title_unicode,
        "artist": beatmap_config.artist,
        "artist_unicode": beatmap_config.artist_unicode,
        "creator": beatmap_config.creator,
        "version": beatmap_config.version,
        "source": beatmap_config.source,
        "background": str(beatmap_path.parent / beatmap.background) if beatmap.background else None,
        "preview_time": beatmap_config.preview_time,
    }

    for key, value in beatmap_args.items():
        if getattr(args, key) is None and value is not None:
            setattr(args, key, value)
            if verbose:
                print(f"Using beatmap {key} {value}")


def compile_default_args(args: InferenceConfig, verbose=True):
    # Populate fair defaults for any inherited args that need to be filled
    default_args = {
        "gamemode": 0,
        "hitsounded": True,
        "keycount": 4,
        "hp_drain_rate": 5,
        "circle_size": 4,
        "overall_difficulty": 8,
        "approach_rate": 9,
        "slider_multiplier": 1.4,
        "slider_tick_rate": 1,
        "bpm": 120,
        "offset": 0,
        "title": "Unknown Title",
        "artist": "Unknown Artist",
        "creator": "Mapperatorinator",
        "version": "Mapperatorinator",
        "source": "",
        "preview_time": -1,
    }

    for key, value in default_args.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
            if verbose:
                print(f"Using default {key} {value}")


def get_tags_dict(args: DictConfig | InferenceConfig):
    return dict(
        model=args.model_path,
        lora=args.lora_path,
        lookback=args.lookback,
        lookahead=args.lookahead,
        beatmap_id=args.beatmap_id,
        difficulty=args.difficulty,
        mapper_id=args.mapper_id,
        year=args.year,
        hitsounded=args.hitsounded,
        hold_note_ratio=args.hold_note_ratio,
        scroll_speed_ratio=args.scroll_speed_ratio,
        descriptors=f"\"[{','.join(args.descriptors)}]\"" if args.descriptors else None,
        negative_descriptors=f"\"[{','.join(args.negative_descriptors)}]\"" if args.negative_descriptors else None,
        timing_leniency=args.timing_leniency,
        seed=args.seed,
        add_to_beatmap=args.add_to_beatmap,
        start_time=args.start_time,
        end_time=args.end_time,
        in_context=f"[{','.join(ctx.value.upper() if isinstance(ctx, ContextType) else ctx for ctx in args.in_context)}]",
        cfg_scale=args.cfg_scale,
        temperature=args.temperature,
        timing_temperature=args.timing_temperature,
        mania_column_temperature=args.mania_column_temperature,
        taiko_hit_temperature=args.taiko_hit_temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        parallel=args.parallel,
        do_sample=args.do_sample,
        num_beams=args.num_beams,
        super_timing=args.super_timing,
        timer_num_beams=args.timer_num_beams,
        timer_bpm_threshold=args.timer_bpm_threshold,
        timer_cfg_scale=args.timer_cfg_scale,
        timer_iterations=args.timer_iterations,
        generate_positions=args.generate_positions,
        diff_cfg_scale=args.diff_cfg_scale,
        max_seq_len=args.max_seq_len,
        overlap_buffer=args.overlap_buffer,
    )


def compile_derived_args(args: InferenceConfig):
    # Any args that can be derived from other args
    derived_args = {
        "title_unicode": args.title,
        "artist_unicode": args.artist,
    }

    for key, value in derived_args.items():
        if getattr(args, key) is None:
            setattr(args, key, value)

    if args.tags is None:
        # Create tags that describes args
        tags = get_tags_dict(args)
        # Filter to all non-default values
        defaults = get_tags_dict(OmegaConf.load("configs/inference/default.yaml"))
        tags = {k: v for k, v in tags.items() if v != defaults[k]}
        # To string separated by spaces
        args.tags = " ".join(f"{k}={v}" for k, v in tags.items())


def compile_args(args: InferenceConfig, verbose=True):
    """Validates and populates missing args."""
    compile_device_and_seed(args, verbose=verbose)
    compile_paths(args)

    if args.beatmap_path:
        compile_args_from_beatmap(args, verbose=verbose)
    else:
        compile_default_args(args, verbose=verbose)

    compile_derived_args(args)


def get_config(args: InferenceConfig):
    # Set defaults for generation config that does not allow an unknown value
    return GenerationConfig(
        gamemode=args.gamemode,
        beatmap_id=args.beatmap_id,
        difficulty=args.difficulty,
        mapper_id=args.mapper_id,
        year=args.year,
        hitsounded=args.hitsounded,
        hp_drain_rate=args.hp_drain_rate,
        circle_size=args.circle_size,
        overall_difficulty=args.overall_difficulty,
        approach_rate=args.approach_rate,
        slider_multiplier=args.slider_multiplier,
        slider_tick_rate=args.slider_tick_rate,
        keycount=args.keycount,
        hold_note_ratio=args.hold_note_ratio,
        scroll_speed_ratio=args.scroll_speed_ratio,
        descriptors=args.descriptors,
        negative_descriptors=args.negative_descriptors,
    ), BeatmapConfig(
        title=args.title,
        title_unicode=args.title_unicode,
        artist=args.artist,
        artist_unicode=args.artist_unicode,
        audio_filename=Path(args.audio_path).name,
        hp_drain_rate=args.hp_drain_rate,
        circle_size=(args.keycount if args.gamemode == 3 else args.circle_size) or 4,
        overall_difficulty=args.overall_difficulty,
        approach_rate=args.approach_rate,
        slider_multiplier=args.slider_multiplier,
        slider_tick_rate=args.slider_tick_rate,
        creator=args.creator,
        version=args.version,
        source=args.source,
        tags=args.tags,
        background_line=background_line(args.background),
        preview_time=args.preview_time,
        bpm=args.bpm,
        offset=args.offset,
        mode=args.gamemode,
    )


def supports_explicit_timing_output(args: InferenceConfig) -> bool:
    return any(ContextType.TIMING in context_type["out"] for context_type in args.train.data.context_types)


def should_generate_timing_context(args: InferenceConfig, output_type: list[ContextType]) -> bool:
    has_empty_or_none_context = len(args.in_context) == 0 or ContextType.NONE in args.in_context
    return has_empty_or_none_context and supports_explicit_timing_output(args) and any(
        context_type in output_type for context_type in [ContextType.TIMING, ContextType.MAP]
    )


def should_load_separate_timing_model(args: InferenceConfig, output_type: list[ContextType] | None = None) -> bool:
    output_type = args.output_type if output_type is None else output_type
    needs_generated_timing = (
        args.super_timing and (len(args.in_context) == 0 or ContextType.NONE in args.in_context)
    ) or should_generate_timing_context(args, output_type)

    if not needs_generated_timing:
        return False

    current_ckpt_path, current_subfolder = resolve_model_checkpoint_path(
        args.model_path,
        gamemode=args.gamemode,
        auto_select_gamemode_model=args.auto_select_gamemode_model,
    )
    base_ckpt_path, base_subfolder = resolve_model_checkpoint_path(
        args.model_path,
        gamemode=args.gamemode,
        auto_select_gamemode_model=False,
    )

    return current_ckpt_path != base_ckpt_path or current_subfolder != base_subfolder


_audio_preloads: dict = {}


_config_bases: dict = {}
_CONFIG_GROUPS = ("train", "diffusion", "inference")


def compose_config(config_name: str, overrides):
    """The config of one request: what hydra.compose(config_name, overrides) returns.

    Composing reads and merges the config files again every time, which takes 0.1 to 0.3 s. A
    process that serves many requests composes each config once without overrides and applies
    plain `key=value` overrides to a copy of it. Anything else (config groups, `+key`, `~key`)
    goes through hydra as before."""
    import copy
    from hydra import compose, initialize_config_dir
    from hydra.core.override_parser.overrides_parser import OverridesParser

    config_dir = str(Path(__file__).resolve().parent / "configs" / "inference")

    def slow(ov):
        with initialize_config_dir(config_dir=config_dir, version_base="1.1"):
            return compose(config_name=config_name, overrides=ov)

    overrides = list(overrides)
    try:
        parsed = OverridesParser.create().parse_overrides(overrides)
        plain = all(not (o.is_delete() or o.is_add() or o.is_force_add() or o.is_sweep_override())
                    and o.package is None and "/" not in o.key_or_group and "@" not in o.key_or_group
                    and o.key_or_group not in _CONFIG_GROUPS for o in parsed)
    except Exception:
        plain = False
    if not plain:
        return slow(overrides)
    base = _config_bases.get(config_name)
    if base is None:
        base = _config_bases[config_name] = slow([])
    cfg = copy.deepcopy(base)
    try:
        for o in parsed:
            OmegaConf.update(cfg, o.key_or_group, o.value(), merge=True)
    except Exception:          # let hydra report what is wrong with the override
        return slow(overrides)
    return cfg


_AUDIO_CACHE_FILES = 16


def load_audio_cached(path: str, sample_rate: int, normalize: bool = True):
    """load_audio_file with the decoded samples kept on disk.

    Decoding a song takes 0.2 to 0.4 s (two ffmpeg processes and a resample), every time a map
    is generated for it. The samples that come out are stored in ~/.cache/mapperatorinator-audio
    under a key made of the file's path, size and modification time, so another seed or
    difficulty of the same song reads them back instead. The newest 16 songs are kept.
    MAPPERATORINATOR_AUDIO_CACHE=0 switches this off."""
    import hashlib
    import time
    import numpy as np
    if os.environ.get("MAPPERATORINATOR_AUDIO_CACHE", "1") == "0":
        return load_audio_file(path, sample_rate, normalize=normalize)
    try:
        st = os.stat(path)
        key = hashlib.sha1(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}|{sample_rate}|{int(normalize)}|1".encode()).hexdigest()
        folder = Path(os.environ.get("MAPPERATORINATOR_AUDIO_CACHE_DIR") or Path.home() / ".cache" / "mapperatorinator-audio")
        cached = folder / f"{key}.npy"
        if cached.exists():
            samples = np.load(cached)
            os.utime(cached)
            return samples
    except Exception:
        return load_audio_file(path, sample_rate, normalize=normalize)
    samples = load_audio_file(path, sample_rate, normalize=normalize)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f"{key}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            np.save(f, samples)
        os.replace(tmp, cached)
        files = sorted(folder.glob("*.npy"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[_AUDIO_CACHE_FILES:] + [p for p in folder.glob("*.tmp") if p.stat().st_mtime < time.time() - 600]:
            old.unlink(missing_ok=True)
    except Exception:      # a cache that cannot be written is not an error
        pass
    return samples


def preload_audio(args: InferenceConfig):
    """Start decoding the input audio in the background. Decoding is mostly an ffmpeg
    subprocess, so it overlaps with model loading instead of following it."""
    path = args.audio_path
    if not path or path in _audio_preloads or not Path(path).is_file():
        return
    box = {}

    def work():
        try:
            box["audio"] = load_audio_cached(path, args.train.data.sample_rate,
                                             normalize=args.train.data.normalize_audio)
        except Exception:  # the foreground load will raise the real error
            pass

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    _audio_preloads[path] = (thread, box)


def generate(
        args: InferenceConfig,
        *,
        audio_path: str = None,
        beatmap_path: str = None,
        output_path: str = None,
        generation_config: GenerationConfig,
        beatmap_config: BeatmapConfig,
        model: Mapperatorinator | InferenceClient,
        tokenizer,
        timing_model: Mapperatorinator | InferenceClient | None = None,
        timing_tokenizer=None,
        diff_model=None,
        diff_tokenizer=None,
        refine_model=None,
        verbose=True,
        logger=None,
):
    audio_path = args.audio_path if audio_path is None else audio_path
    beatmap_path = args.beatmap_path if beatmap_path is None else beatmap_path
    output_path = args.output_path if output_path is None else output_path
    logger = get_default_logger() if logger is None else logger.getChild(__name__)

    # Do some validation
    if not Path(audio_path).exists() or not Path(audio_path).is_file():
        raise FileNotFoundError(f"Provided audio file path does not exist: {audio_path}")
    if beatmap_path:
        beatmap_path_obj = Path(beatmap_path)
        if not beatmap_path_obj.exists() or not beatmap_path_obj.is_file():
            raise FileNotFoundError(f"Provided beatmap file path does not exist: {beatmap_path}")
        # Validate beatmap file type
        if beatmap_path_obj.suffix.lower() != '.osu':
            raise ValueError(f"Beatmap file must have .osu extension: {beatmap_path}")
    if (output_path is None or output_path == "") and (not args.add_to_beatmap or not args.overwrite_reference_beatmap or args.export_osz):
        raise ValueError("Output path is required.")

    preprocessor = Preprocessor(args, parallel=args.parallel)
    processor = Processor(args, model, tokenizer)
    postprocessor = Postprocessor(args, logger=logger)

    audio = None
    preload = _audio_preloads.pop(audio_path, None)
    if preload is not None:
        preload[0].join()
        audio = preload[1].get("audio")
    if audio is None:
        audio = preprocessor.load(audio_path)
    sequences = preprocessor.segment(audio)
    extra_in_context = {}
    output_type = args.output_type.copy()
    timing_model = model if timing_model is None else timing_model
    timing_tokenizer = tokenizer if timing_tokenizer is None else timing_tokenizer

    # Auto generate timing if not provided in in_context and required for the model and this output_type
    timing_events, timing_times, timing = None, None, None
    if args.super_timing and (len(args.in_context) == 0 or ContextType.NONE in args.in_context):
        super_timing_generator = SuperTimingGenerator(args, timing_model, timing_tokenizer)
        timing_events, timing_times = super_timing_generator.generate(audio, generation_config, verbose=verbose)
        timing = postprocessor.generate_timing(timing_events)
        extra_in_context[ContextType.TIMING] = timing
        if ContextType.TIMING in output_type:
            output_type.remove(ContextType.TIMING)
    elif should_generate_timing_context(args, output_type):
        # Generate timing context with the base model and reuse it for the main generation pass.
        timing_processor = Processor(args, timing_model, timing_tokenizer)
        timing_events, timing_times = timing_processor.generate(
            sequences=sequences,
            generation_config=generation_config,
            in_context=[ContextType.NONE],
            out_context=[ContextType.TIMING],
            beatmap_path=beatmap_path,
            verbose=verbose,
        )[0]
        timing_events, timing_times = events_of_type(timing_events, timing_times, TIMING_TYPES)
        timing = postprocessor.generate_timing(timing_events)
        extra_in_context[ContextType.TIMING] = timing
        if ContextType.TIMING in output_type:
            output_type.remove(ContextType.TIMING)
    elif ContextType.TIMING in args.in_context or (
            args.train.data.add_timing and any(t in args.in_context for t in [ContextType.GD, ContextType.NO_HS])):
        # Exact timing is provided in the other beatmap, so we don't need to generate it
        timing = [tp for tp in Beatmap.from_path(Path(beatmap_path)).timing_points if tp.parent is None]

    # Generate beatmap
    if len(output_type) > 0:
        result = processor.generate(
            sequences=sequences,
            generation_config=generation_config,
            in_context=args.in_context,
            out_context=output_type,
            beatmap_path=beatmap_path,
            extra_in_context=extra_in_context,
            verbose=verbose,
        )

        events, _ = reduce(merge_events, result)

        if timing is None and (ContextType.TIMING in args.output_type or args.train.data.add_timing):
            timing = postprocessor.generate_timing(events)

        # Resnap timing events
        if args.resnap_events and timing is not None:
            events = postprocessor.resnap_events(events, timing)
    else:
        events = timing_events

    # Generate positions with diffusion
    if args.generate_positions and args.gamemode in [0, 2] and ContextType.MAP in output_type:
        diffusion_pipeline = DiffisionPipeline(args, diff_model, diff_tokenizer, refine_model)
        events = diffusion_pipeline.generate(
            events=events,
            generation_config=generation_config,
            timing=timing,
            verbose=verbose,
        )

    result = postprocessor.generate(
        events=events,
        beatmap_config=beatmap_config,
        timing=timing,
    )

    if args.add_to_beatmap:
        result = postprocessor.add_to_beatmap(result, beatmap_path)
        if verbose:
            logger.info(f"Merged generated content with reference beatmap")

    if args.add_to_beatmap and args.overwrite_reference_beatmap:
        output_osu_path = Path(beatmap_path)
    else:
        # noinspection PyTypeChecker
        output_osu_path = Path(output_path) / f"beatmap{str(uuid.uuid4().hex)}.osu"

    if args.export_osz:
        # noinspection PyTypeChecker
        result_path = Path(output_path) / f"beatmap{str(uuid.uuid4().hex)}.osz"
        postprocessor.export_osz(result_path, result, output_osu_path.name, audio_path, args.background)
        if verbose:
            logger.info(f"Generated .osz saved to {result_path}")
    else:
        result_path = output_osu_path
        postprocessor.write_result(result_path, result)
        if verbose:
            logger.info(f"Generated beatmap saved to {result_path}")


    return result, result_path


def load_model_with_server(ckpt_path: str | Path | None, t5_args: TrainConfig, device, max_batch_size: int = 8,
                           use_server: bool = False, precision: str = "fp32", attn_implementation: str = "sdpa",
                           eval_mode: bool = True, lora_path=None, gamemode: int | None = None,
                           auto_select_gamemode_model: bool = True, fast_decoder_loop: bool = False):
    model_loader, tokenizer_loader = load_model_loaders(
        ckpt_path=ckpt_path,
        t5_args=t5_args,
        device=device,
        precision=precision,
        attn_implementation=attn_implementation,
        eval_mode=eval_mode,
        pickle_module=routed_pickle,
        lora_path=lora_path,
        gamemode=gamemode,
        auto_select_gamemode_model=auto_select_gamemode_model,
    )

    return InferenceClient(
        model_loader,
        tokenizer_loader,
        max_batch_size=max_batch_size,
        fast_decoder_loop=fast_decoder_loop,
        socket_path=get_server_address(
            ckpt_path,
            lora_path=lora_path,
            gamemode=gamemode,
            auto_select_gamemode_model=auto_select_gamemode_model,
        ),
    ) if use_server else model_loader(), tokenizer_loader()


def get_server_address(
        ckpt_path_str: str | Path | None,
        lora_path: str | Path | None = None,
        gamemode: int | None = None,
        auto_select_gamemode_model: bool = True,
):
    """
    Get a valid socket address for the OS and model version.
    """
    resolved_ckpt_path, subfolder = resolve_model_checkpoint_path(
        ckpt_path_str,
        gamemode=gamemode,
        auto_select_gamemode_model=auto_select_gamemode_model,
    )
    ckpt_path_str = "" if not resolved_ckpt_path else (resolved_ckpt_path.as_posix() if isinstance(resolved_ckpt_path, Path) else str(resolved_ckpt_path))
    if subfolder:
        ckpt_path_str = f"{ckpt_path_str}/{subfolder}"
    ckpt_subfolder = get_model_checkpoint_subfolder(resolved_ckpt_path, subfolder)
    effective_lora_path, _ = resolve_compatible_lora_path(
        lora_path,
        ckpt_subfolder=ckpt_subfolder,
        verbose=False,
    )
    if effective_lora_path:
        effective_lora_str = effective_lora_path.as_posix() if isinstance(effective_lora_path, Path) else str(effective_lora_path)
        ckpt_path_str = f"{ckpt_path_str}__lora__{effective_lora_str}"
    ckpt_path_str = ckpt_path_str.replace(" ", "_").replace("/", "_").replace("\\", "_").replace(".", "_")
    # Check if the OS supports Unix sockets
    if os.name == 'posix':
        # Use a Unix socket for Linux and macOS
        return f"/tmp/{ckpt_path_str}.sock"
    else:
        # Use a Windows named pipe
        return fr"\\.\pipe\{ckpt_path_str}"


def load_diff_model(
        ckpt_path,
        diff_args: DiffusionTrainConfig,
        device,
):
    if not os.path.exists(ckpt_path) and ckpt_path != "":
        tokenizer_file = cached_file(ckpt_path, "tokenizer.pkl")
        model_file = cached_file(ckpt_path, "model_ema.pkl")
    else:
        ckpt_path = Path(ckpt_path)
        tokenizer_file = ckpt_path / "tokenizer.pkl"
        model_file = ckpt_path / "model_ema.pkl"

    tokenizer_state = torch.load(tokenizer_file, pickle_module=routed_pickle, weights_only=False)
    tokenizer = osu_diffusion.utils.tokenizer.Tokenizer()
    tokenizer.load_state_dict(tokenizer_state)

    ema_state = torch.load(model_file, pickle_module=routed_pickle, weights_only=False, map_location=device)
    model = DiT_models[diff_args.model.model](
        context_size=diff_args.model.context_size,
        class_size=tokenizer.num_tokens,
    ).to(device)
    model.load_state_dict(ema_state)
    model.eval()  # important!
    return model, tokenizer


def load_generation_models(args: InferenceConfig, verbose: bool = True, timing=None):
    """Load the main model and, when the timing pass needs it, the base model (or take an
    already loaded (timing_model, timing_tokenizer) pair from `timing`).
    -> (model, tokenizer, timing_model, timing_tokenizer)

    (One after the other: transformers' from_pretrained is not thread-safe, and loading
    is bound by Python anyway, so threads gain nothing.)"""
    # With the MLX backend the PyTorch weights are only a source to copy from (and a
    # fallback), so they are loaded on the CPU and moved to the device only if needed.
    lazy_torch = ((args.mlx or args.tree_decoder) and not args.use_server and not args.super_timing
                  and not args.parallel and args.num_beams == 1)
    load_device = "cpu" if lazy_torch else args.device
    kw = dict(max_batch_size=args.max_batch_size, use_server=args.use_server, precision=args.precision,
              attn_implementation=args.attn_implementation, gamemode=args.gamemode,
              fast_decoder_loop=args.fast_decoder_loop)
    model, tokenizer = load_model_with_server(args.model_path, args.train, load_device, lora_path=args.lora_path,
                                              auto_select_gamemode_model=args.auto_select_gamemode_model, **kw)
    timing_model, timing_tokenizer = None, None
    if should_load_separate_timing_model(args):
        if verbose:
            print("Using base model for timing generation.")
        if timing is not None:
            timing_model, timing_tokenizer = timing
        else:
            timing_model, timing_tokenizer = load_model_with_server(args.model_path, args.train, load_device,
                                                                    auto_select_gamemode_model=False, **kw)
    if lazy_torch:
        if args.mlx:
            from osuT5.osuT5.inference.mlx_decode import keep_torch_weights_on_cpu as keep
        else:
            from osuT5.osuT5.inference.tree_decode import keep_torch_weights_on_cpu_tree as keep
        for m in (model, timing_model):
            if m is not None:
                keep(m, args.device)
    return model, tokenizer, timing_model, timing_tokenizer


@hydra.main(config_path="configs/inference", config_name="v32", version_base="1.1")
def main(args: InferenceConfig):
    args = OmegaConf.to_object(args) if isinstance(args, DictConfig) else args
    compile_args(args)
    setup_inference_environment(args.seed)
    preload_audio(args)

    model, tokenizer, timing_model, timing_tokenizer = load_generation_models(args)

    diff_model, diff_tokenizer, refine_model = None, None, None
    if args.generate_positions:
        diff_model, diff_tokenizer = load_diff_model(args.diff_ckpt, args.diffusion, args.device)

        if os.path.exists(args.diff_refine_ckpt):
            refine_model = load_diff_model(args.diff_refine_ckpt, args.diffusion, args.device)[0]

        if args.compile:
            diff_model.forward = torch.compile(diff_model.forward, mode="reduce-overhead", fullgraph=True)

    generation_config, beatmap_config = get_config(args)

    return generate(
        args,
        generation_config=generation_config,
        beatmap_path=args.beatmap_path,
        beatmap_config=beatmap_config,
        model=model,
        tokenizer=tokenizer,
        timing_model=timing_model,
        timing_tokenizer=timing_tokenizer,
        diff_model=diff_model,
        diff_tokenizer=diff_tokenizer,
        refine_model=refine_model,
    )


if __name__ == "__main__":
    main()
