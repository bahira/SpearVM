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


# ---- transformer primitives (softmax / layernorm / adam / training GEMM) ----
_softmax_f32 = _dll.spur_softmax_f32
_softmax_f32.argtypes = [_PF, ctypes.c_longlong, ctypes.c_longlong]
_softmax_f32.restype = None
_softmax_f64 = _dll.spur_softmax_f64
_softmax_f64.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_longlong,
                         ctypes.c_longlong]
_softmax_f64.restype = None

_PD = ctypes.POINTER(ctypes.c_double)
_ln_f32 = _dll.spur_layernorm_f32
_ln_f32.argtypes = [_PF, _PF, _PF, _PF, ctypes.c_longlong, ctypes.c_longlong,
                    ctypes.c_float]
_ln_f32.restype = None
_ln_f64 = _dll.spur_layernorm_f64
_ln_f64.argtypes = [_PD, _PD, _PD, _PD, ctypes.c_longlong, ctypes.c_longlong,
                    ctypes.c_double]
_ln_f64.restype = None

_adam_f32 = _dll.spur_adam_f32
_adam_f32.argtypes = [_PF, _PF, _PF, _PF, ctypes.c_longlong] + [ctypes.c_float] * 4
_adam_f32.restype = None

_mm_gelu_train = _dll.spur_matmul_nt_gelu_f32_train
_mm_gelu_train.argtypes = [_PF, _PF, _PF, _PF, _PF,
                           ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong]
_mm_gelu_train.restype = None


def _f32_or_f64(x):
    return np.float32 if np.asarray(x).dtype == np.float32 else np.float64


def softmax(x):
    """Row-wise softmax over the last axis (SpearVM kernel). Returns a copy."""
    x = np.ascontiguousarray(x)
    dt = _f32_or_f64(x)
    x = x.astype(dt, copy=False)
    out = np.ascontiguousarray(x).reshape(-1, x.shape[-1]).copy()
    if dt == np.float32:
        _softmax_f32(out.ctypes.data_as(_PF), out.shape[0], out.shape[1])
    else:
        _softmax_f64(out.ctypes.data_as(_PD), out.shape[0], out.shape[1])
    return out.reshape(x.shape)


def layernorm(x, g=None, b=None, eps=1e-5):
    """Row-wise layer norm over the last axis, optional affine (SpearVM kernel)."""
    x = np.ascontiguousarray(x)
    dt = _f32_or_f64(x)
    x = x.astype(dt, copy=False)
    cols = x.shape[-1]
    rows = x.size // cols
    out = np.empty_like(x)
    if g is not None:
        g = np.ascontiguousarray(g, dtype=dt)
    if b is not None:
        b = np.ascontiguousarray(b, dtype=dt)
    gp = g.ctypes.data_as(_PF) if g is not None else None
    bp = b.ctypes.data_as(_PF) if b is not None else None
    if dt == np.float32:
        _ln_f32(x.ctypes.data_as(_PF), gp, bp, out.ctypes.data_as(_PF),
                rows, cols, eps)
    else:
        _ln_f64(x.ctypes.data_as(_PD),
                g.ctypes.data_as(_PD) if g is not None else None,
                b.ctypes.data_as(_PD) if b is not None else None,
                out.ctypes.data_as(_PD), rows, cols, eps)
    return out


def adam_update(p, g, m, v, step_size, b1, b2, eps2):
    """In-place Adam on flat float32 buffers (SpearVM kernel). Returns False
    (and does nothing) when the buffers are not float32 contiguous."""
    arrays = [p, g, m, v]
    if any(np.asarray(a).dtype != np.float32 or not np.asarray(a).flags.c_contiguous
           for a in arrays):
        return False
    n = p.size
    if n == 0:
        return True
    _adam_f32(p.ctypes.data_as(_PF), g.ctypes.data_as(_PF),
              m.ctypes.data_as(_PF), v.ctypes.data_as(_PF), n,
              float(step_size), float(b1), float(b2), float(eps2))
    return True


def matmul_nt_gelu_train(a, b, bias=None):
    """Like matmul_nt_gelu (float32 only) but also returns the pre-activation:
    (gelu(A.B^T + bias), A.B^T + bias). Needed by training backwards passes."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    m, k = a.shape
    n = b.shape[0]
    c = np.empty((m, n), dtype=np.float32)
    pre = np.empty((m, n), dtype=np.float32)
    bp = None
    if bias is not None:
        bias = np.ascontiguousarray(bias, dtype=np.float32)
        bp = bias.ctypes.data_as(_PF)
    _mm_gelu_train(a.ctypes.data_as(_PF), b.ctypes.data_as(_PF), bp,
                   c.ctypes.data_as(_PF), pre.ctypes.data_as(_PF), m, k, n)
    return c, pre


_linear_attn_f32 = _dll.spur_linear_attn_f32
_linear_attn_f32.argtypes = ([_PF] * 4 + [ctypes.c_longlong] * 4
                             + [ctypes.c_float, ctypes.c_int])
_linear_attn_f32.restype = None


def linear_attn_kernel(q, k, v, eps=1e-6, normalize=True):
    """O(N) causal linear attention in the SpearVM C kernel (float32).
    q, k, v: (B, T, h, hd) -> out (B, T, h, hd); hd <= 64."""
    q = np.ascontiguousarray(q, dtype=np.float32)
    k = np.ascontiguousarray(k, dtype=np.float32)
    v = np.ascontiguousarray(v, dtype=np.float32)
    assert q.ndim == 4 and q.shape == k.shape == v.shape
    B, T, h, hd = q.shape
    assert hd <= 64, "spur_linear_attn_f32 supports hd <= 64"
    out = np.empty_like(q)
    _linear_attn_f32(q.ctypes.data_as(_PF), k.ctypes.data_as(_PF),
                     v.ctypes.data_as(_PF), out.ctypes.data_as(_PF),
                     B, T, h, hd, float(eps), 1 if normalize else 0)
    return out


_attn_f32 = _dll.spur_attn_f32
_attn_f32.argtypes = ([_PF] * 5 + [ctypes.c_longlong] * 6
                      + [ctypes.c_float] + [ctypes.c_longlong] * 3)
_attn_f32.restype = None


def attn_kernel(q, k, v, scale=None, t_past=0, start=0, window=0,
                want_probs=False):
    """Fused causal attention in the SpearVM C kernel (float32):
    out = softmax(scale . q k^T + mask) v.

    q: (B, T, H, dh); k, v: (B, T_all, Hkv, dh) with Hkv a divisor of H
    (GQA/MQA: query head h reads kv head h // (H/Hkv)). Query row t is at
    absolute position t_past+t, cache column j at start+j, and a key is
    visible when abs_k <= abs_q and abs_k > abs_q - window (0 = no lower
    bound). dh <= 64. Returns (out (B,T,H,dh), probs (B,H,T,T_all) or None)."""
    q = np.ascontiguousarray(q, dtype=np.float32)
    k = np.ascontiguousarray(k, dtype=np.float32)
    v = np.ascontiguousarray(v, dtype=np.float32)
    assert q.ndim == k.ndim == v.ndim == 4
    B, T, H, dh = q.shape
    T_all, Hkv = k.shape[1], k.shape[2]
    assert k.shape[0] == v.shape[0] == B and k.shape[3] == v.shape[3] == dh
    assert H % Hkv == 0, "kv heads must divide query heads"
    assert dh <= 64, "spur_attn_f32 supports dh <= 64"
    if scale is None:
        scale = 1.0 / np.sqrt(dh)
    out = np.empty((B, T, H, dh), np.float32)
    probs = np.empty((B, H, T, T_all), np.float32) if want_probs else None
    pp = probs.ctypes.data_as(_PF) if probs is not None else None
    _attn_f32(q.ctypes.data_as(_PF), k.ctypes.data_as(_PF),
              v.ctypes.data_as(_PF), out.ctypes.data_as(_PF), pp,
              B, T, T_all, H, Hkv, dh, float(scale),
              int(t_past), int(start), int(window))
    return out, probs


_topk_f32 = _dll.spur_topk_f32
_topk_f32.argtypes = [_PF, ctypes.c_longlong, ctypes.c_longlong, _PF,
                      ctypes.POINTER(ctypes.c_longlong)]
_topk_f32.restype = None


def topk(x, k):
    """Top-k values and indices (descending, ties by smaller index) in the
    SpearVM C kernel: O(n log k), no full sort. NaN is skipped; missing slots
    come back as (-inf, -1). Returns (vals, idx)."""
    x = np.ascontiguousarray(x, dtype=np.float32).ravel()
    k = max(0, min(int(k), x.size))
    vals = np.empty(k, np.float32)
    idx = np.empty(k, np.int64)
    _topk_f32(x.ctypes.data_as(_PF), x.size, k, vals.ctypes.data_as(_PF),
              idx.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)))
    return vals, idx


_bf16_gemv = _dll.spur_gemv_bf16a_f32w
_bf16_gemv.argtypes = [ctypes.POINTER(ctypes.c_uint16), _PF, _PF,
                      ctypes.c_longlong, ctypes.c_longlong]
_bf16_gemv.restype = None
_kulisch = _dll.spur_kulisch_sum_f32
_kulisch.argtypes = [_PF, ctypes.c_longlong, ctypes.POINTER(ctypes.c_double)]
_kulisch.restype = ctypes.c_int


def bf16_widen(x):
    """uint16 bf16 bit patterns -> float32 exactly (low 16 bits are zero)."""
    x = np.asarray(x)
    return bf16_to_f32(np.ascontiguousarray(x, np.uint16).ravel()).reshape(x.shape)


def gemv_bf16a_f32w(x, w):
    """w @ bf16_widen(x) in the C kernel: bf16 activations x f32 weights on
    plain AVX2 (no avx512_bf16 needed). x (n,) uint16, w (m, n) float32."""
    x = np.ascontiguousarray(x, dtype=np.uint16).ravel()
    w = np.ascontiguousarray(w, dtype=np.float32)
    m, n = w.shape
    if x.size != n:
        raise ValueError(f"gemv_bf16a_f32w: x has {x.size} values, w expects {n}")
    y = np.empty(m, np.float32)
    _bf16_gemv(x.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
               w.ctypes.data_as(_PF), y.ctypes.data_as(_PF),
               ctypes.c_longlong(m), ctypes.c_longlong(n))
    return y


def kulisch_sum(x):
    """Exact f32 sum in the C kernel (Kulisch buckets + residual check).
    Returns (sum: float, exact: bool); NaN/Inf propagate with exact False.
    exact means the returned double IS the exact rational sum."""
    x = np.ascontiguousarray(x, dtype=np.float32).ravel()
    out = ctypes.c_double(0.0)
    st = _kulisch(x.ctypes.data_as(_PF), ctypes.c_longlong(x.size),
                  ctypes.byref(out))
    return out.value, st == 0


_bf16_to_f32 = _dll.spur_bf16_to_f32
_bf16_to_f32.argtypes = [ctypes.POINTER(ctypes.c_uint16), _PF, ctypes.c_longlong]
_bf16_to_f32.restype = None
_f32_to_bf16 = _dll.spur_f32_to_bf16
_f32_to_bf16.argtypes = [_PF, ctypes.POINTER(ctypes.c_uint16), ctypes.c_longlong]
_f32_to_bf16.restype = None
_bf16_gemv_bwd = _dll.spur_gemv_bf16a_f32w_backward
_bf16_gemv_bwd.argtypes = [_PF, ctypes.POINTER(ctypes.c_uint16), _PF, _PF, _PF,
                          ctypes.c_longlong, ctypes.c_longlong]
_bf16_gemv_bwd.restype = None


def bf16_to_f32(bits):
    """bf16 bit patterns -> float32, exact widening in the C kernel."""
    bits = np.ascontiguousarray(bits, dtype=np.uint16).ravel()
    out = np.empty(bits.size, np.float32)
    _bf16_to_f32(bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                 out.ctypes.data_as(_PF), ctypes.c_longlong(bits.size))
    return out


def f32_to_bf16(x):
    """float32 -> bf16 bit patterns (round to nearest even), C kernel."""
    x = np.ascontiguousarray(x, dtype=np.float32).ravel()
    out = np.empty(x.size, np.uint16)
    _f32_to_bf16(x.ctypes.data_as(_PF),
                 out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                 ctypes.c_longlong(x.size))
    return out


def gemv_bf16a_f32w_backward(dy, x, w):
    """Gradients of gemv_bf16a_f32w (y = w @ bf16(x)) -> (dx (n,), dW (m, n)),
    both float32; dW is accumulated from zero."""
    dy = np.ascontiguousarray(dy, dtype=np.float32).ravel()
    x = np.ascontiguousarray(x, dtype=np.uint16).ravel()
    w = np.ascontiguousarray(w, dtype=np.float32)
    m, n = w.shape
    if dy.size != m or x.size != n:
        raise ValueError("gemv_bf16a_f32w_backward: shape mismatch")
    dx = np.empty(n, np.float32)
    dw = np.zeros((m, n), np.float32)
    _bf16_gemv_bwd(dy.ctypes.data_as(_PF),
                   x.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                   w.ctypes.data_as(_PF), dx.ctypes.data_as(_PF),
                   dw.ctypes.data_as(_PF), ctypes.c_longlong(m),
                   ctypes.c_longlong(n))
    return dx, dw


_cpu_vnni = _dll.spur_cpu_vnni
_cpu_vnni.restype = ctypes.c_int
_dot_i16_i8 = _dll.spur_dot_i16_i8
_dot_i16_i8.argtypes = [ctypes.POINTER(ctypes.c_short),
                       ctypes.POINTER(ctypes.c_byte), ctypes.c_longlong]
_dot_i16_i8.restype = ctypes.c_longlong


def has_vnni():
    """True when the CPU has AVX-512 VNNI (the int16 x int8 dot fast path)."""
    return bool(_cpu_vnni())


def dot_i16_i8(a, b):
    """Exact int64 dot of int16 x int8 in the C kernel (AVX-512 VNNI when the
    CPU has it, scalar otherwise - same exact result)."""
    a = np.ascontiguousarray(a, dtype=np.int16).ravel()
    b = np.ascontiguousarray(b, dtype=np.int8).ravel()
    if a.size != b.size:
        raise ValueError(f"dot_i16_i8: {a.size} vs {b.size} elements")
    return int(_dot_i16_i8(a.ctypes.data_as(ctypes.POINTER(ctypes.c_short)),
                          b.ctypes.data_as(ctypes.POINTER(ctypes.c_byte)),
                          ctypes.c_longlong(a.size)))


from .histogram_softmax import ResidualQuantIndex  # noqa: E402,F401
from .bf16_codec import predict_top7_ratio  # noqa: E402,F401
from .closed_forms import (  # noqa: E402,F401
    adjoint_query,
    e8_roots,
    eigvalsh_3x3_cardano,
    procrustes_align,
    project_e8,
    strip_boilerplate_mean_pool,
    wasserstein1_1d,
)
from .hkv_pager import (  # noqa: E402,F401
    L4ColdPager,
    TieredAttentionKV,
    allocate_kv_groups,
    layer_by_layer_prefill,
    run_anti_saturation_benchmark,
)
from .lastkv import (  # noqa: E402,F401
    LastKVCache,
    fused_blend_kv,
    run_lastkv_hkv_synergy_benchmark,
    shared_v_online_attention,
)
from .dyadic_kv import (  # noqa: E402,F401
    GATE_ALWAYS,
    GATE_CERTIFIED,
    GATE_OFF,
    BlockBound,
    DyadicBucket,
    DyadicKVConfig,
    DyadicKVMemory,
    DyadicStepResult,
    HKVDyadicHybrid,
    HybridStepResult,
    Partition,
    ResidualBucket,
    SpecVerifyResult,
    apply_rope,
    bench_hkv_dyadic_synergy,
    build_compacted_pos_map,
    compute_partition,
    exact_rope_attention,
    make_pi_b_mask,
    make_rope_freqs,
    project_pi_b,
    quantize_uniform,
    run_hybrid_speculative_decode,
    spec_verify_dyadic_greedy,
    spec_verify_dyadic_sample,
)
