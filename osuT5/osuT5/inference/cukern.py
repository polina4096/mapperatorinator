"""Run hand-written CUDA kernels on PyTorch tensors, with nothing but ctypes.

PyTorch ships the CUDA runtime compiler (nvrtc) and the driver exposes the launch
API, so no toolkit, compiler or extra package is needed: the source is compiled to
PTX once (and kept on disk), loaded into PyTorch's own CUDA context and launched on
PyTorch's current stream. Launches issued while a ``torch.cuda.graph`` capture is
open are recorded into that graph like any other kernel.

    mod = Module(source, defines={"R": 16})
    k = mod.kernel("rowlinear")
    k((n_blocks,), (256,), x, w, y, 768, 2304)      # tensors pass as pointers, ints as int32

Arguments are baked into a captured graph, so anything that changes between replays
must be read by the kernel from a tensor.
"""
from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import sys

import torch

_nvrtc = None
_cuda = None
_modules = []      # keep loaded modules alive


class KernelError(RuntimeError):
    pass


def _load_libs():
    global _nvrtc, _cuda
    if _cuda is not None:
        return
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if sys.platform == "win32":
        names = [p for p in glob.glob(os.path.join(torch_lib, "nvrtc64_*.dll")) if ".alt." not in p]
        cuda_name = "nvcuda.dll"
    else:
        site = os.path.dirname(os.path.dirname(torch.__file__))
        names = (glob.glob(os.path.join(torch_lib, "libnvrtc.so*"))
                 + glob.glob(os.path.join(site, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so*"))
                 + ["libnvrtc.so"])
        names = [p for p in names if "builtins" not in p]
        cuda_name = "libcuda.so.1"
    err = None
    for name in names:
        try:
            _nvrtc = ctypes.CDLL(name)
            break
        except OSError as e:      # pragma: no cover
            err = e
    if _nvrtc is None:
        raise KernelError(f"CUDA runtime compiler (nvrtc) not found: {err}")
    try:
        _cuda = ctypes.CDLL(cuda_name)
    except OSError as e:          # pragma: no cover
        raise KernelError(f"CUDA driver library not found: {e}") from e
    _cuda.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p, ctypes.c_void_p,
                                                                                ctypes.c_void_p]


def _nvrtc_max_arch():
    """Newest real architecture the loaded nvrtc can compile for."""
    _load_libs()
    n = ctypes.c_int()
    if not hasattr(_nvrtc, "nvrtcGetNumSupportedArchs") or _nvrtc.nvrtcGetNumSupportedArchs(ctypes.byref(n)) != 0:
        return (7, 5)
    archs = (ctypes.c_int * n.value)()
    _nvrtc.nvrtcGetSupportedArchs(archs)
    top = max(archs)
    return (top // 10, top % 10)


def _check(code, what):
    if code != 0:
        raise KernelError(f"{what} failed with CUDA error {code}")


def _cache_dir():
    base = os.environ.get("TREE_KERNEL_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "mapperatorinator-kernels")
    os.makedirs(base, exist_ok=True)
    return base


def compile_ptx(source: str, options: list[str]) -> bytes:
    _load_libs()
    major, minor = ctypes.c_int(), ctypes.c_int()
    _nvrtc.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
    key = hashlib.sha256("\0".join([source, *options, f"{major.value}.{minor.value}"]).encode()).hexdigest()[:24]
    path = os.path.join(_cache_dir(), key + (".cubin" if any(o.startswith("--gpu-architecture=sm_") for o in options) else ".ptx"))
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    prog = ctypes.c_void_p()
    _check(_nvrtc.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), b"tree_kernels.cu", 0, None, None), "nvrtcCreateProgram")
    opts = (ctypes.c_char_p * len(options))(*[o.encode() for o in options])
    code = _nvrtc.nvrtcCompileProgram(prog, len(options), opts)
    if code != 0:
        size = ctypes.c_size_t()
        _nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        _nvrtc.nvrtcGetProgramLog(prog, log)
        raise KernelError("kernel compilation failed:\n" + log.value.decode(errors="replace"))
    size = ctypes.c_size_t()
    cubin = any(o.startswith("--gpu-architecture=sm_") for o in options)
    get_size, get = (_nvrtc.nvrtcGetCUBINSize, _nvrtc.nvrtcGetCUBIN) if cubin else (_nvrtc.nvrtcGetPTXSize, _nvrtc.nvrtcGetPTX)
    _check(get_size(prog, ctypes.byref(size)), "nvrtcGetCUBINSize" if cubin else "nvrtcGetPTXSize")
    ptx = ctypes.create_string_buffer(size.value)
    _check(get(prog, ptx), "nvrtcGetCUBIN" if cubin else "nvrtcGetPTX")
    _nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    tmp = path + f".{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(ptx.raw)
    os.replace(tmp, path)
    return ptx.raw


class Kernel:
    def __init__(self, func, name):
        self.func = func
        self.name = name

    def attrs(self) -> dict:
        """Registers per thread, local (spill/stack) bytes per thread, static shared bytes."""
        out = {}
        for name, code in _ATTRS.items():
            v = ctypes.c_int()
            _cuda.cuFuncGetAttribute(ctypes.byref(v), code, self.func)
            out[name] = v.value
        return out

    def __call__(self, grid, block, *args, shared: int = 0):
        """Launch on PyTorch's current stream. Tensors pass as device pointers, bools/ints as
        int32, floats as float32, None as a null pointer."""
        holders, ptrs = [], (ctypes.c_void_p * len(args))()
        for i, a in enumerate(args):
            if isinstance(a, torch.Tensor):
                h = ctypes.c_void_p(a.data_ptr())
            elif a is None:
                h = ctypes.c_void_p(0)
            elif isinstance(a, float):
                h = ctypes.c_float(a)
            else:
                h = ctypes.c_int(int(a))
            holders.append(h)
            ptrs[i] = ctypes.addressof(h)
        g = tuple(grid) + (1,) * (3 - len(grid))
        b = tuple(block) + (1,) * (3 - len(block))
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        _check(_cuda.cuLaunchKernel(self.func, g[0], g[1], g[2], b[0], b[1], b[2], shared, stream, ptrs, None),
               f"launch of {self.name}")


_ATTRS = {"registers": 4, "local_bytes": 3, "shared_bytes": 1, "max_threads": 0}


class Module:
    def __init__(self, source: str, defines: dict | None = None, options: list[str] | None = None):
        _load_libs()
        torch.cuda.init()
        torch.zeros(1, device="cuda")           # makes PyTorch's context current on this thread
        ctx = ctypes.c_void_p()
        _check(_cuda.cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
        if not ctx.value:
            raise KernelError("no current CUDA context")
        major, minor = torch.cuda.get_device_capability()
        # Machine code for this GPU (no JIT step when the module loads), where the compiler knows it.
        arch = f"sm_{major}{minor}" if (major, minor) <= _nvrtc_max_arch() else f"compute_{min(major * 10 + minor, 90)}"
        opts = [f"--gpu-architecture={arch}", "--std=c++14", "-default-device"]
        opts += [f"-D{k}={v}" for k, v in sorted((defines or {}).items())] + list(options or [])
        ptx = compile_ptx(source, opts)
        self._ptx = ctypes.create_string_buffer(ptx, len(ptx))
        self.handle = ctypes.c_void_p()
        _check(_cuda.cuModuleLoadData(ctypes.byref(self.handle), self._ptx), "cuModuleLoadData")
        self._kernels: dict = {}
        _modules.append(self)

    def kernel(self, name: str) -> Kernel:
        k = self._kernels.get(name)
        if k is None:
            func = ctypes.c_void_p()
            _check(_cuda.cuModuleGetFunction(ctypes.byref(func), self.handle, name.encode()), f"lookup of kernel {name}")
            k = self._kernels[name] = Kernel(func, name)
        return k


class Gemm:
    """y = h @ W^T through cuBLAS directly: operands in the tensors' own type (fp16 or fp32),
    the sums and the result always in fp32.

    PyTorch's half-precision matmul rounds its result back to fp16; cuBLAS itself can
    take fp16 operands (on the tensor cores) and deliver the fp32 sums, which removes
    that rounding at no cost. Calls made while a ``torch.cuda.graph`` capture is open are
    recorded like PyTorch's own. The workspace is a tensor that lives as long as this
    object, so the pointers a captured graph holds stay valid.
    """

    _R16F, _R32F, _COMPUTE_32F = 2, 0, 68

    def __init__(self):
        torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if sys.platform == "win32":
            names = glob.glob(os.path.join(torch_lib, "cublas64_*.dll"))
        else:
            site = os.path.dirname(os.path.dirname(torch.__file__))
            names = (glob.glob(os.path.join(torch_lib, "libcublas.so*"))
                     + glob.glob(os.path.join(site, "nvidia", "cublas", "lib", "libcublas.so*")) + ["libcublas.so"])
        lib, err = None, None
        for name in names:
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError as e:      # pragma: no cover
                err = e
        if lib is None or not hasattr(lib, "cublasGemmEx"):
            raise KernelError(f"cuBLAS not found: {err}")
        self.lib = lib
        lib.cublasGemmEx.argtypes = (
            [ctypes.c_void_p] + [ctypes.c_int] * 5 + [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                                      ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                                      ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int])
        lib.cublasSetStream_v2.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        torch.zeros(1, device="cuda")
        self.handle = ctypes.c_void_p()
        _check(lib.cublasCreate_v2(ctypes.byref(self.handle)), "cublasCreate")
        self.workspace = torch.empty(4096 * 1024, dtype=torch.uint8, device="cuda")
        self._set_workspace = getattr(lib, "cublasSetWorkspace_v2", None)
        if self._set_workspace is not None:
            self._set_workspace.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        self._one, self._zero = ctypes.c_float(1.0), ctypes.c_float(0.0)

    def __call__(self, W: torch.Tensor, h: torch.Tensor, y: torch.Tensor, accumulate: bool = False):
        """y = h @ W^T, or y += h @ W^T with accumulate. W: (n_out, n_in), h: (rows, n_in), both
        contiguous and of one type; y: (rows, n_out) fp32, contiguous."""
        n_out, n_in = W.shape
        code = self._R16F if W.dtype == torch.float16 else self._R32F
        lib = self.lib
        _check(lib.cublasSetStream_v2(self.handle, torch.cuda.current_stream().cuda_stream), "cublasSetStream")
        if self._set_workspace is not None:     # setting the stream resets the workspace to cuBLAS's own
            _check(self._set_workspace(self.handle, self.workspace.data_ptr(), self.workspace.numel()), "cublasSetWorkspace")
        # Row-major (rows, n) buffers are column-major (n, rows) matrices: y^T = W h^T.
        _check(lib.cublasGemmEx(self.handle, 1, 0, n_out, h.shape[0], n_in, ctypes.byref(self._one), W.data_ptr(), code, n_in,
                                h.data_ptr(), code, n_in, ctypes.byref(self._one if accumulate else self._zero), y.data_ptr(),
                                self._R32F, n_out, self._COMPUTE_32F, -1), "cublasGemmEx")
