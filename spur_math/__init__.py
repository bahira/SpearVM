import ctypes
import glob
import os
import platform
import shutil
import subprocess

import numpy as np

# les noyaux sont des intrinsics x86 AVX2/FMA : refus clair ailleurs
if platform.machine().lower() not in ("x86_64", "amd64"):
    raise ImportError(
        f"spur_math : architecture '{platform.machine()}' non supportee "
        "(noyaux AVX2 x86-64 uniquement ; Mac ARM/Apple Silicon non couvert)."
    )

_PKG = os.path.dirname(os.path.abspath(__file__))
_SRC_C = os.path.join(_PKG, "src", "spur_kernels.c")


def _try_compile():
    """Pas de binaire embarque (sdist Linux/macOS) : compilation unique en cache."""
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc or not os.path.exists(_SRC_C):
        return None
    cache = os.environ.get("SPUR_CACHE_DIR",
                           os.path.join(_PKG, "_native"))
    try:
        os.makedirs(cache, exist_ok=True)
    except OSError:
        import tempfile
        cache = os.path.join(tempfile.gettempdir(), "spur_math_native")
        os.makedirs(cache, exist_ok=True)
    out = os.path.join(cache, "libspur_kernels.so")
    if not os.path.exists(out):
        cmd = [cc, "-O3", "-mavx2", "-mfma", "-fopenmp", "-shared",
               "-o", out, _SRC_C]
        try:
            subprocess.check_call(cmd)
        except (subprocess.CalledProcessError, OSError):
            return None
    return out


_dll_path = os.path.join(_PKG, "spur_kernels.dll")
if not os.path.exists(_dll_path):
    cands = sorted(glob.glob(os.path.join(_PKG, "libspur_kernels*.so"))) or \
            sorted(glob.glob(os.path.join(_PKG, "_native",
                                          "libspur_kernels*.so")))
    if cands:
        _dll_path = cands[0]
    else:
        _compiled = _try_compile()
        if _compiled:
            _dll_path = _compiled
        else:
            raise ImportError(
                "spur_math : binaire introuvable et compilation impossible.\n"
                "- Windows : reinstallez depuis le wheel win_amd64\n"
                "- Linux/macOS : installez gcc/clang puis reessayez ; ou:\n"
                "  gcc -O3 -mavx2 -mfma -fopenmp -shared "
                "-o spur_math/libspur_kernels.so src/spur_kernels.c"
            )

_pkg_dir = os.path.dirname(os.path.abspath(_dll_path))
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(_pkg_dir)  # runtimes MinGW a cote du .dll

_dll = ctypes.CDLL(_dll_path)

# refus propre (au lieu de SIGILL) sur CPU sans AVX2+FMA
_dll.spur_cpu_ok.restype = ctypes.c_int
if not _dll.spur_cpu_ok():
    raise ImportError(
        "spur_math : ce paquet requiert un CPU avec AVX2 et FMA "
        "(Intel Haswell 2013+, AMD Zen 2017+)."
    )


def _bind(name):
    f = getattr(_dll, name)
    f.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                  ctypes.c_longlong]
    f.restype = None
    return f


_batch_gelu = _bind("spur_batch_gelu")
_batch_erf = _bind("spur_batch_erf")
_batch_tanh = _bind("spur_batch_tanh")
_batch_gelu_quintic = _bind("spur_batch_gelu_quintic")
_batch_gelu_erf = _bind("spur_batch_gelu_erf")


def _bind_mm(name, with_bias=False):
    f = getattr(_dll, name)
    if with_bias:
        f.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                      ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
                      ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong]
    else:
        f.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                      ctypes.POINTER(ctypes.c_double),
                      ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong]
    f.restype = None
    return f


def _bind_bw(name):
    f = getattr(_dll, name)
    f.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                  ctypes.POINTER(ctypes.c_double), ctypes.c_longlong]
    f.restype = None
    return f


_matmul_nt = _bind_mm("spur_matmul_nt")
_matmul_nt_gelu = _bind_mm("spur_matmul_nt_gelu", with_bias=True)
_gelu_backward = _bind_bw("spur_batch_gelu_backward")

_PF = ctypes.POINTER(ctypes.c_float)
_batch_gelu_f32 = getattr(_dll, "spur_batch_gelu_f32")
_batch_gelu_f32.argtypes = [_PF, _PF, ctypes.c_longlong]
_batch_gelu_f32.restype = None

_matmul_nt_f32 = getattr(_dll, "spur_matmul_nt_f32")
_matmul_nt_f32.argtypes = [_PF, _PF, _PF] + [ctypes.c_longlong] * 3
_matmul_nt_f32.restype = None

_matmul_nt_gelu_f32 = getattr(_dll, "spur_matmul_nt_gelu_f32")
_matmul_nt_gelu_f32.argtypes = [_PF, _PF, ctypes.c_void_p, _PF] + [
    ctypes.c_longlong] * 3
_matmul_nt_gelu_f32.restype = None

_gelu_backward_f32 = getattr(_dll, "spur_batch_gelu_backward_f32")
_gelu_backward_f32.argtypes = [_PF, _PF, _PF, ctypes.c_longlong]
_gelu_backward_f32.restype = None

for _n in ("spur_batch_erf_backward", "spur_batch_tanh_backward",
           "spur_batch_sigmoid_backward"):
    _f = getattr(_dll, _n)
    _f.argtypes = [ctypes.POINTER(ctypes.c_double)] * 3 + [ctypes.c_longlong]
    _f.restype = None
_erf_backward = _dll.spur_batch_erf_backward
_tanh_backward = _dll.spur_batch_tanh_backward
_sigmoid_backward = _dll.spur_batch_sigmoid_backward


def matmul_nt(a, b):
    """C = A . B^T. a:(m,k), b:(n,k) -> (m,n). float32 ou float64."""
    dt = np.float32 if np.asarray(a).dtype == np.float32 else np.float64
    a = np.ascontiguousarray(a, dtype=dt)
    b = np.ascontiguousarray(b, dtype=dt)
    m, k = a.shape
    n = b.shape[0]
    c = np.zeros((m, n), dtype=dt)
    if dt == np.float32:
        _matmul_nt_f32(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                       b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                       c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                       m, k, n)
    else:
        _matmul_nt(a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                   b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                   c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                   m, k, n)
    return c


def matmul_nt_gelu(a, b, bias=None):
    """C = gelu(A . B^T + bias) fusionne. float32 ou float64. bias:(n,) ou None."""
    dt = np.float32 if np.asarray(a).dtype == np.float32 else np.float64
    a = np.ascontiguousarray(a, dtype=dt)
    b = np.ascontiguousarray(b, dtype=dt)
    m, k = a.shape
    n = b.shape[0]
    c = np.zeros((m, n), dtype=dt)
    bp = None
    if bias is not None:
        bias = np.ascontiguousarray(bias, dtype=dt)
        assert bias.shape == (n,), f"bias attendu ({n},), recu {bias.shape}"
        bp = bias.ctypes.data_as(ctypes.c_void_p)
    if dt == np.float32:
        _matmul_nt_gelu_f32(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            bp,
                            c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            m, k, n)
    else:
        _matmul_nt_gelu(a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        bp,
                        c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        m, k, n)
    return c


def gelu_backward(dY, x):
    """dX = dY * gelu'(x). float32 ou float64."""
    dt = np.float32 if np.asarray(x).dtype == np.float32 else np.float64
    dYc = np.ascontiguousarray(dY, dtype=dt)
    xc = np.ascontiguousarray(x, dtype=dt)
    out = np.zeros_like(xc)
    if dt == np.float32:
        _gelu_backward_f32(dYc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                           xc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                           out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                           xc.size)
    else:
        _gelu_backward(dYc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                       xc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                       out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                       xc.size)
    return out


def matmul_backward(dY, A, B):
    """Gradients de C=A.B^T : retourne (dA, dB).

    NT : out[i,j]=sum_k X[i,k]*Y[j,k] =>
      dA[m,p] = sum_n dY[m,n]*B[n,p]  -> matmul_nt(dY,   B.T)
      dB[n,p] = sum_m dY[m,n]*A[m,p]  -> matmul_nt(dY.T, A.T)
    """
    dY = np.asarray(dY)
    dt = np.float32 if dY.dtype == np.float32 else np.float64
    dA = matmul_nt(dY, np.ascontiguousarray(np.asarray(B, dtype=dt).T))
    dB = matmul_nt(np.ascontiguousarray(dY.T),
                   np.ascontiguousarray(np.asarray(A, dtype=dt).T))
    return dA, dB


def erf_backward(dY, x):
    """dX = dY * erf_approx'(x)."""
    dYc = np.ascontiguousarray(dY, dtype=np.float64)
    xc = np.ascontiguousarray(x, dtype=np.float64)
    out = np.zeros_like(xc)
    _erf_backward(dYc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                  xc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                  out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                  xc.size)
    return out


def tanh_backward(dY, x):
    """dX = dY * tanh_approx'(x)."""
    dYc = np.ascontiguousarray(dY, dtype=np.float64)
    xc = np.ascontiguousarray(x, dtype=np.float64)
    out = np.zeros_like(xc)
    _tanh_backward(dYc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                   xc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                   out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                   xc.size)
    return out


def sigmoid_backward(dY, x):
    """dX = dY * sigmoid_approx'(x)."""
    dYc = np.ascontiguousarray(dY, dtype=np.float64)
    xc = np.ascontiguousarray(x, dtype=np.float64)
    out = np.zeros_like(xc)
    _sigmoid_backward(dYc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                      xc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                      out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                      xc.size)
    return out


def gelu(x):
    """GELU approximatif AVX2. Erreur max 0.079 sur [-2,2] (f32: +1e-6 bruit)."""
    if np.asarray(x).dtype == np.float32:
        xc = np.ascontiguousarray(x, dtype=np.float32)
        out = np.zeros_like(xc)
        _batch_gelu_f32(xc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        xc.size)
        return out
    xc = np.ascontiguousarray(x, dtype=np.float64)
    out = np.zeros_like(xc)
    _batch_gelu(xc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xc.size)
    return out


def gelu_quintic(x):
    """GELU v2 quintique smoothstep certifie. Linf 0.0174 sur [-3.5,3.5],
    MSE 1.35e-4 sur [-4,4], queue bornee sur R. f64 uniquement."""
    xc = np.ascontiguousarray(x, dtype=np.float64)
    out = np.zeros_like(xc)
    _batch_gelu_quintic(xc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        xc.size)
    return out


def gelu_erf(x):
    """GELU haute precision via erf_v2 certifie : Linf 2.05e-5, MSE 8.3e-11.
    ~850x plus precis que gelu_quintic. f64 uniquement."""
    xc = np.ascontiguousarray(x, dtype=np.float64)
    out = np.zeros_like(xc)
    _batch_gelu_erf(xc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    xc.size)
    return out


def erf(x):
    """erf approximatif AVX2. Erreur max 0.011 sur [-2, 2]."""
    xc = np.ascontiguousarray(x, dtype=np.float64)
    out = np.zeros_like(xc)
    fn = _batch_erf
    fn(xc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
       out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xc.size)
    return out


def tanh(x):
    """tanh approximatif AVX2. Erreur max 0.008 sur [-3, 3]."""
    xc = np.ascontiguousarray(x, dtype=np.float64)
    out = np.zeros_like(xc)
    fn = _batch_tanh
    fn(xc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
       out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xc.size)
    return out


# ---- poids pre-packes (inference) -------------------------------------------
_PFc = ctypes.c_void_p
_pack_nt_f32 = _dll.spur_pack_nt_f32
_pack_nt_f32.argtypes = [_PF, ctypes.c_longlong, ctypes.c_longlong]
_pack_nt_f32.restype = _PFc
_free_packed = _dll.spur_free_packed
_free_packed.argtypes = [_PFc]
_free_packed.restype = None
_avx512_active = _dll.spur_avx512_active
_avx512_active.restype = ctypes.c_int
_cpu_has_avx512 = _dll.spur_cpu_has_avx512
_cpu_has_avx512.restype = ctypes.c_int
_mm_packed = _dll.spur_matmul_nt_f32_packed
_mm_packed.argtypes = [_PF, _PFc, _PF] + [ctypes.c_longlong] * 3
_mm_packed.restype = None
_mmg_packed = _dll.spur_matmul_nt_gelu_f32_packed
_mmg_packed.argtypes = [_PF, _PFc, _PFc, _PF] + [ctypes.c_longlong] * 3
_mmg_packed.restype = None


class PackedNT:
    """Poids W (n,k) float32 pre-packes une fois, reutilises a chaque appel.

    Pour l'inference : le packing de B (≈30 % du temps a M=128) n'est fait qu'une fois.
    Sans AVX-512, retombe sur matmul_nt / matmul_nt_gelu (memes resultats).
    """

    def __init__(self, W):
        self.W = np.ascontiguousarray(W, dtype=np.float32)
        self.n, self.k = self.W.shape
        self._h = None
        if _avx512_active():
            self._h = _pack_nt_f32(self.W.ctypes.data_as(_PF), self.n, self.k)

    def __del__(self):
        h = getattr(self, "_h", None)
        if h:
            _free_packed(h)
            self._h = None

    def _ptr(self, a):
        return a.ctypes.data_as(_PF)

    def matmul(self, A):
        """C = A . W^T ; A (m,k) float32."""
        A = np.ascontiguousarray(A, dtype=np.float32)
        if self._h is None:
            return matmul_nt(A, self.W)
        m = A.shape[0]
        C = np.empty((m, self.n), dtype=np.float32)
        _mm_packed(self._ptr(A), self._h, self._ptr(C), m, self.k, self.n)
        return C

    def matmul_gelu(self, A, bias=None):
        """C = gelu(A . W^T + bias) ; A (m,k) float32, bias (n,) float32 ou None."""
        A = np.ascontiguousarray(A, dtype=np.float32)
        if bias is not None:
            bias = np.ascontiguousarray(bias, dtype=np.float32)
        if self._h is None:
            return matmul_nt_gelu(A, self.W, bias)
        m = A.shape[0]
        C = np.empty((m, self.n), dtype=np.float32)
        bp = bias.ctypes.data_as(_PFc) if bias is not None else None
        _mmg_packed(self._ptr(A), self._h, bp, self._ptr(C), m, self.k, self.n)
        return C
