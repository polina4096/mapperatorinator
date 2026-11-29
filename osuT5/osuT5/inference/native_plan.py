"""The guess planner in native code (Rust, see treeplan/), loaded through ctypes.

The planner runs between every two decode steps, while the GPU waits. In Python it costs
tens of microseconds on a fast desktop CPU and close to a millisecond on an old server CPU,
which is as much as the GPU step itself. The native version does the same work in a few
microseconds and produces exactly the same plans.

The library is looked up in this order:
  1. the path in TREEPLAN_LIB,
  2. treeplan/target/release (a local `cargo build --release`),
  3. treeplan/bin/<platform> (a prebuilt copy, if the repository ships one),
and is built with cargo on first use when cargo is installed. Without it everything falls
back to the Python planner. TREE_NATIVE=0 switches the native planner off.
"""
from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys

import numpy as np

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "treeplan")
_ABI = 5
_lib = None
_tried = False
why_missing = None

_i64p = ctypes.POINTER(ctypes.c_int64)


def _file_name():
    if sys.platform == "win32":
        return "treeplan.dll"
    return "libtreeplan.dylib" if sys.platform == "darwin" else "libtreeplan.so"


def _platform_tag():
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    return f"{system}-{machine}"


def _candidates():
    env = os.environ.get("TREEPLAN_LIB")
    if env:
        yield env
    yield os.path.join(_DIR, "target", "release", _file_name())
    yield os.path.join(_DIR, "bin", _platform_tag(), _file_name())


def build(quiet=True):
    """Build the library with cargo. -> True if it is there afterwards."""
    cargo = shutil.which("cargo")
    if cargo is None:
        return False
    try:
        subprocess.run([cargo, "build", "--release", "--offline"], cwd=_DIR, check=True,
                       stdout=subprocess.DEVNULL if quiet else None, stderr=subprocess.DEVNULL if quiet else None)
    except Exception:
        return False
    return os.path.exists(os.path.join(_DIR, "target", "release", _file_name()))


def _open(path):
    lib = ctypes.CDLL(path)
    lib.tp_abi.restype = ctypes.c_int32
    if lib.tp_abi() != _ABI:
        raise OSError(f"{path} was built from another version of treeplan")
    v, i64, f64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double
    lib.tp_new.restype = v
    lib.tp_new.argtypes = [v, ctypes.c_size_t, i64, i64, f64, i64, v, ctypes.c_size_t, v, ctypes.c_size_t]
    lib.tp_free.argtypes = [v]
    lib.tp_start_window.argtypes = [v, v, ctypes.c_size_t]
    lib.tp_observe.argtypes = [v, i64]
    lib.tp_plan.restype = i64
    lib.tp_plan.argtypes = [v, i64, i64, v, ctypes.c_size_t, v, ctypes.c_size_t, v, v, v]
    lib.tp_session.restype = v
    lib.tp_session.argtypes = [v, v, v, v, v, v, ctypes.c_size_t, v, ctypes.c_size_t, v, ctypes.c_size_t, v, ctypes.c_size_t]
    lib.tp_session_free.argtypes = [v]
    lib.tp_begin.restype = i64
    lib.tp_begin.argtypes = [v, i64]
    lib.tp_after_round.restype = i64
    lib.tp_after_round.argtypes = [v, v]
    lib.tp_pos.restype = i64
    lib.tp_pos.argtypes = [v]
    lib.tp_mono.argtypes = [v, v]
    lib.tp_tokens.restype = ctypes.c_size_t
    lib.tp_tokens.argtypes = [v, v, ctypes.c_size_t]
    return lib


def library():
    """The loaded library, or None (why_missing then says why)."""
    global _lib, _tried, why_missing
    if _tried:
        return _lib
    _tried = True
    if os.environ.get("TREE_NATIVE", "1") == "0":
        why_missing = "switched off with TREE_NATIVE=0"
        return None
    src = os.path.join(_DIR, "src", "lib.rs")
    local = os.path.join(_DIR, "target", "release", _file_name())
    stale = os.path.exists(local) and os.path.exists(src) and os.path.getmtime(local) < os.path.getmtime(src)
    if (stale or not any(os.path.exists(p) for p in _candidates())) and os.environ.get("TREE_NATIVE_BUILD", "1") != "0":
        build()
    errors = []
    for path in _candidates():
        if os.path.exists(path):
            try:
                _lib = _open(path)
                return _lib
            except OSError as e:
                errors.append(str(e))
    why_missing = "; ".join(errors) or "not built (install Rust and run `cargo build --release` in " + _DIR + ")"
    return None


def _arr(values, dtype=np.int64):
    return np.ascontiguousarray(values, dtype=dtype)


class NativeSpeculator:
    """Same interface and same results as mlx_decode._Speculator."""

    def __init__(self, kind_of, ts_lo, ts_hi, floor, branch, row_sizes, extra_ranges=None):
        self.lib = library()
        if self.lib is None:
            raise RuntimeError(why_missing)
        self.ts_lo, self.ts_hi = ts_lo, ts_hi
        self.floor, self.branch, self.row_sizes = floor, branch, tuple(row_sizes)
        kinds = _arr(kind_of, np.int32)
        sizes = _arr(self.row_sizes)
        er = _arr(extra_ranges if extra_ranges is not None else (), np.int64)
        self.handle = self.lib.tp_new(kinds.ctypes.data, len(kinds), ts_lo, ts_hi, float(floor), int(branch),
                                      sizes.ctypes.data, len(sizes), er.ctypes.data if len(er) else 0, len(er))
        self._out = np.zeros((3, 64), dtype=np.int64)

    def __del__(self):
        lib, handle = getattr(self, "lib", None), getattr(self, "handle", None)
        if lib is not None and handle:
            lib.tp_free(handle)
            self.handle = None

    def start_window(self, prompt):
        p = _arr(prompt)
        self.lib.tp_start_window(self.handle, p.ctypes.data, len(p))

    def observe(self, tok):
        self.lib.tp_observe(self.handle, int(tok))

    def plan(self, max_rows, max_depth, samples=None, path=None):
        out = self._out
        if max_rows > out.shape[1]:
            out = self._out = np.zeros((3, max_rows), dtype=np.int64)
        drawn = _arr(samples if samples is not None and path else ())
        rows = _arr(path if samples is not None and path else ())
        n = self.lib.tp_plan(self.handle, int(max_rows), int(max_depth), drawn.ctypes.data, len(drawn),
                             rows.ctypes.data, len(rows), out[0].ctypes.data, out[1].ctypes.data, out[2].ctypes.data)
        return out[0, :n].tolist(), out[1, :n].tolist(), out[2, :n].tolist()


class Session:
    """The host side of one window on the CUDA tree decoder: everything between two replays."""

    def __init__(self, guesser: NativeSpeculator, dec, mono, rand, total, eos_ids, pad_token_id, max_rows, max_chain):
        self.lib = guesser.lib
        self._keep = (guesser, dec.hi_np, dec.hf_np, dec.hout_np)
        cfg = _arr([dec.o_tok, dec.o_dep, dec.o_ts, dec.o_act, dec.o_anc, dec.o_src, dec.o_last, max_chain, total,
                    dec.pos, dec.cap, max_rows, pad_token_id or 0, mono.last, int(bool(mono.active))])
        rand = np.ascontiguousarray(rand, dtype=np.float32)
        sos, eos, sizes = _arr(sorted(mono.sos)), _arr(sorted(eos_ids)), _arr(dec.row_sizes)
        self.handle = self.lib.tp_session(guesser.handle, dec.hi_np.ctypes.data, dec.hf_np.ctypes.data,
                                          dec.hout_np.ctypes.data, cfg.ctypes.data, rand.ctypes.data, len(rand),
                                          sos.ctypes.data, len(sos), eos.ctypes.data, len(eos), sizes.ctypes.data, len(sizes))
        self.info = np.zeros(3, dtype=np.int64)       # redraw row, its uniform's index, cache position
        self._info_p = self.info.ctypes.data

    def __del__(self):
        lib, handle = getattr(self, "lib", None), getattr(self, "handle", None)
        if lib is not None and handle:
            lib.tp_session_free(handle)
            self.handle = None

    def begin(self, first_token):
        return self.lib.tp_begin(self.handle, int(first_token))

    def after_round(self):
        return self.lib.tp_after_round(self.handle, self._info_p)

    @property
    def pos(self):
        return self.lib.tp_pos(self.handle)

    def tokens(self):
        n = self.lib.tp_tokens(self.handle, None, 0)
        out = np.zeros(max(n, 1), dtype=np.int64)
        self.lib.tp_tokens(self.handle, out.ctypes.data, n)
        return out[:n].tolist()

    def mono_state(self):
        out = np.zeros(2, dtype=np.int64)
        self.lib.tp_mono(self.handle, out.ctypes.data)
        return int(out[0]), bool(out[1])
