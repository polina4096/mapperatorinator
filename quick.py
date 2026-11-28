"""Generate beatmaps through a warm background process.

A cold run spends several seconds on Python imports, model loading and (on CUDA)
compiling/capturing the decode graphs before it generates anything. This script keeps
one process alive that has all of that done: the first call starts it, later calls
only pay for the generation itself. The process exits on its own after a while idle,
which also frees the GPU memory it holds.

  python quick.py SONG [SONG ...] [--gamemode 0] [--difficulty 6.8] [--seed 42]
                  [--out DIR] [--config v32] [-- extra=hydra overrides=here]
  python quick.py --serve [--idle 900]      run the server in the foreground
  python quick.py --stop                    stop a running server

The client side needs nothing but the standard library, so it starts instantly.
"""
import argparse
import contextlib
import json
import os
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent
PORT = int(os.environ.get("MAPPERATORINATOR_PORT", 47653))
LOG = REPO / "logs" / "quick-server.log"


# --------------------------------------------------------------------------- server
def serve(idle: float):
    t0 = time.perf_counter()
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    import torch
    import inference
    from accelerate.utils import set_seed

    models = {}      # what was loaded for which request shape

    def get_models(args):
        key = (args.model_path, args.gamemode, args.precision, args.lora_path, args.device,
               args.auto_select_gamemode_model, bool(args.mlx))
        if key not in models:
            # the base model of the timing pass is the same for every game mode: keep one copy
            base = ("timing", args.model_path, args.precision, args.lora_path, args.device, bool(args.mlx))
            loaded = inference.load_generation_models(args, verbose=False, timing=models.get(base))
            if loaded[2] is not None:
                models[base] = loaded[2:]
            models[key] = loaded
        return models[key]

    audio_cache = {}     # (path, size, mtime) -> decoded samples, for the last few songs

    class _Done:
        def join(self):
            pass

    def generate(overrides, config):
        t = time.perf_counter()
        with initialize_config_dir(config_dir=str(REPO / "configs" / "inference"), version_base="1.1"):
            cfg = compose(config_name=config, overrides=overrides)
        args = OmegaConf.to_object(cfg)
        inference.compile_args(args, verbose=False)
        inference.setup_inference_environment(args.seed)
        # Decoded audio of a song generated before is reused (another seed or difficulty of it).
        st = os.stat(args.audio_path)
        akey = (os.path.abspath(args.audio_path), st.st_size, st.st_mtime_ns)
        if akey in audio_cache:
            inference._audio_preloads[args.audio_path] = (_Done(), {"audio": audio_cache[akey]})
        inference.preload_audio(args)
        box = inference._audio_preloads.get(args.audio_path, (None, {}))[1]
        model, tokenizer, timing_model, timing_tokenizer = get_models(args)
        t_loaded = time.perf_counter()
        set_seed(args.seed)
        generation_config, beatmap_config = inference.get_config(args)
        os.makedirs(args.output_path, exist_ok=True)
        _, path = inference.generate(
            args, generation_config=generation_config, beatmap_path=args.beatmap_path,
            beatmap_config=beatmap_config, model=model, tokenizer=tokenizer,
            timing_model=timing_model, timing_tokenizer=timing_tokenizer, verbose=True)
        if box.get("audio") is not None and akey not in audio_cache:
            while len(audio_cache) >= 3:
                audio_cache.pop(next(iter(audio_cache)))
            audio_cache[akey] = box["audio"]
        return dict(ok=True, path=str(path), seed=args.seed, load_seconds=round(t_loaded - t, 2),
                    seconds=round(time.perf_counter() - t, 2))

    sock = socket.create_server(("127.0.0.1", PORT))
    sock.settimeout(idle)
    print(f"[quick] serving on 127.0.0.1:{PORT} after {time.perf_counter() - t0:.1f}s of start-up; "
          f"exits after {idle:.0f}s idle", flush=True)
    while True:
        try:
            conn, _ = sock.accept()
        except socket.timeout:
            print("[quick] idle, exiting", flush=True)
            return
        with conn:
            try:
                conn.settimeout(None)
                req = json.loads(conn.makefile("r", encoding="utf-8").readline())
                if req.get("cmd") == "stop":
                    conn.sendall(b'{"ok": true}\n')
                    return
                if req.get("cmd") == "ping":
                    conn.sendall(b'{"ok": true}\n')
                    continue
                try:
                    # The generator's own messages and progress bars go to the client as they happen.
                    stream = _Forward(conn)
                    with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                        reply = generate(req["overrides"], req.get("config", "v32"))
                except Exception:
                    reply = dict(ok=False, error=traceback.format_exc())
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                print(f"[quick] {reply}", flush=True)
                conn.sendall((json.dumps(reply) + "\n").encode("utf-8"))
            except Exception:      # a broken client must not take the server down
                traceback.print_exc()


class _Forward:
    """A text stream that sends what is written to it to the client, as {"out": text} lines."""

    def __init__(self, conn):
        self.conn = conn

    def write(self, text):
        if text:
            try:
                self.conn.sendall((json.dumps({"out": text}) + "\n").encode("utf-8"))
            except OSError:      # the client went away: generation carries on regardless
                pass
        return len(text)

    def flush(self):
        pass

    def isatty(self):
        return False


# --------------------------------------------------------------------------- client
_NOISE = ("Using default ", "UserWarning", "return _VF", "warnings.warn")


def _show(text, state):
    """Print forwarded output: whole lines, minus the generator's routine notices."""
    state["buf"] += text
    while True:
        cut = min((i for i in (state["buf"].find("\n"), state["buf"].find("\r")) if i >= 0), default=-1)
        if cut < 0:
            return
        line, end, state["buf"] = state["buf"][:cut], state["buf"][cut], state["buf"][cut + 1:]
        if not line.strip() or any(n in line for n in _NOISE):
            continue
        sys.stdout.write(("\r" + line) if end == "\r" else (line + "\n"))
        sys.stdout.flush()


def request(payload, timeout=None, show=False):
    with socket.create_connection(("127.0.0.1", PORT), timeout=2) as s:
        s.settimeout(timeout)
        s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        state = {"buf": ""}
        for line in s.makefile("r", encoding="utf-8"):
            msg = json.loads(line)
            if "out" in msg:
                if show:
                    _show(msg["out"], state)
                continue
            if show:
                sys.stdout.write("\n")
            return msg
        raise OSError("the server closed the connection")


def running() -> bool:
    try:
        return bool(request({"cmd": "ping"}, timeout=5).get("ok"))
    except OSError:
        return False


def start_server(idle: float):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--serve", "--idle", str(idle)]
    with open(LOG, "ab") as log:
        if os.name == "nt":
            base = 0x08000000 | 0x00000200          # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
            try:                                    # leave the launching terminal's job where allowed
                subprocess.Popen(cmd, stdout=log, stderr=log, stdin=subprocess.DEVNULL, creationflags=base | 0x01000000)
            except OSError:
                subprocess.Popen(cmd, stdout=log, stderr=log, stdin=subprocess.DEVNULL, creationflags=base)
        else:
            subprocess.Popen(cmd, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
    deadline = time.time() + 180
    while time.time() < deadline:
        if running():
            return
        time.sleep(0.2)
    raise SystemExit(f"the server did not come up; see {LOG}")


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="*")
    ap.add_argument("--gamemode", type=int, default=0, help="0 std, 1 taiko, 2 catch, 3 mania")
    ap.add_argument("--difficulty", type=float, default=None, help="star rating")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=str(REPO.parent / "output"))
    ap.add_argument("--config", default="v32")
    ap.add_argument("--idle", type=float, default=900, help="seconds the server stays up without requests")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--stop", action="store_true")
    opts = ap.parse_args(argv)

    if opts.serve:
        return serve(opts.idle)
    if opts.stop:
        try:
            request({"cmd": "stop"}, timeout=10)
            print("server stopped")
        except OSError:
            print("no server running")
        return
    if not opts.songs:
        ap.error("give at least one song")

    t_all = time.perf_counter()
    if not running():
        print("starting the server (the first map also waits for the models to load) ...", flush=True)
        start_server(opts.idle)
        print(f"  up after {time.perf_counter() - t_all:.1f}s", flush=True)
    for song in opts.songs:
        song = Path(song).expanduser().resolve()
        if not song.is_file():
            print(f"skipping {song}: not a file")
            continue
        over = [f"audio_path='{song.as_posix()}'", f"output_path='{Path(opts.out).expanduser().resolve().as_posix()}'",
                f"gamemode={opts.gamemode}", f"title='{song.stem}'", "export_osz=true"]
        if opts.difficulty is not None:
            over.append(f"difficulty={opts.difficulty}")
        if opts.seed is not None:
            over.append(f"seed={opts.seed}")
        t0 = time.perf_counter()
        reply = request({"overrides": over + extra, "config": opts.config}, show=True)
        if reply.get("ok"):
            print(f"{song.name}: {time.perf_counter() - t0:.1f}s (seed {reply['seed']}"
                  + (f", {reply['load_seconds']:.1f}s of it loading models" if reply["load_seconds"] > 0.5 else "")
                  + f") -> {reply['path']}", flush=True)
        else:
            print(f"{song.name}: failed\n{reply.get('error')}", flush=True)


if __name__ == "__main__":
    main()
