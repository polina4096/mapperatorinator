"""Generate several difficulties of one or more songs in a single process.

Everything that does not depend on the difficulty is done once: Python start-up and
model loading (once per run), audio decoding, the timing pass and the audio encoder
(once per song). Each difficulty after the first costs only its own decode. The
difficulties of a song share one timing and are packed into one .osz.

  python mapset.py SONG [SONG ...] --diffs 3.5 5.5 8 [--gamemode 1] [--seed 42]
                   [--out DIR] [--config v32] [-- extra=hydra overrides=here]

The first difficulty listed is generated with model timing; the others reuse it.
"""
import argparse
import os
import sys
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="+")
    ap.add_argument("--diffs", nargs="+", type=float, required=True, help="star ratings, e.g. 3.5 5.5 8")
    ap.add_argument("--gamemode", type=int, default=1, help="0 std, 1 taiko, 2 catch, 3 mania")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=str(REPO.parent / "output"))
    ap.add_argument("--config", default="v32")
    ap.add_argument("--creator", default="Mapperatorinator")
    opts = ap.parse_args(argv)

    t_start = time.perf_counter()
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    import inference
    from osuT5.osuT5.dataset.data_utils import load_audio_file
    from accelerate.utils import set_seed

    def make_args(song: Path, work: Path, difficulty: float, reference: Path | None):
        over = [f"audio_path='{song}'", f"output_path='{work}'", f"gamemode={opts.gamemode}",
                f"difficulty={difficulty}", f"title='{song.stem}'", f"creator='{opts.creator}'",
                f"version='{opts.creator} {difficulty:g}'"]
        if opts.seed is not None:
            over.append(f"seed={opts.seed}")
        if reference is not None:     # reuse the first difficulty's timing
            over += [f"beatmap_path='{reference}'", "in_context=[TIMING]"]
        with initialize_config_dir(config_dir=str(REPO / "configs" / "inference"), version_base="1.1"):
            cfg = compose(config_name=opts.config, overrides=over + extra)
        args = OmegaConf.to_object(cfg)
        inference.compile_args(args, verbose=False)
        return args

    out_dir = Path(opts.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = None
    for song in (Path(s).expanduser().resolve() for s in opts.songs):
        if not song.is_file():
            print(f"skipping {song}: not a file")
            continue
        work = out_dir / f"{song.stem} (mapset)"
        work.mkdir(parents=True, exist_ok=True)
        t_song = time.perf_counter()
        audio = None
        reference = None
        osus = []
        for difficulty in opts.diffs:
            t0 = time.perf_counter()
            args = make_args(song, work, difficulty, reference)
            if models is None:
                inference.setup_inference_environment(args.seed)
                inference.preload_audio(args)
                models = inference.load_generation_models(args, verbose=False)
            if audio is None:
                pre = inference._audio_preloads.pop(str(song), None)
                if pre is not None:
                    pre[0].join()
                    audio = pre[1].get("audio")
                if audio is None:
                    audio = load_audio_file(str(song), args.train.data.sample_rate,
                                            normalize=args.train.data.normalize_audio)
            # hand the decoded audio to generate() instead of decoding it again
            done = _Done()
            inference._audio_preloads[args.audio_path] = (done, {"audio": audio})
            set_seed(args.seed)
            generation_config, beatmap_config = inference.get_config(args)
            model, tokenizer, timing_model, timing_tokenizer = models
            _, path = inference.generate(
                args, generation_config=generation_config, beatmap_path=args.beatmap_path,
                beatmap_config=beatmap_config, model=model, tokenizer=tokenizer,
                timing_model=timing_model, timing_tokenizer=timing_tokenizer, verbose=False)
            osus.append(Path(path))
            reference = reference or Path(path)
            print(f"  {song.stem} [{difficulty:g}]: {time.perf_counter() - t0:.1f}s -> {Path(path).name}", flush=True)
        osz = out_dir / f"{song.stem} - {opts.creator}.osz"
        with zipfile.ZipFile(osz, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(song, song.name)
            for p in osus:
                z.write(p, p.name)
        print(f"{song.stem}: {len(osus)} difficulties in {time.perf_counter() - t_song:.1f}s -> {osz}", flush=True)
    print(f"total {time.perf_counter() - t_start:.1f}s")


class _Done:
    """Stands in for a finished preload thread."""

    def join(self):
        pass


if __name__ == "__main__":
    main()
