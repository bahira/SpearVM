"""Bindings JIT (map kernel multi-entrees) - Linux x86-64 & Windows x64.

Compile la lib dans un cache nomme par le hash de contenu des sources
(spur_posix.c sous Linux/SysV, spur.c sous Windows/Win64 + include/*.h) :
une source modifiee change le nom, donc un rebuild, jamais un binaire perime.
    gcc -O2 -mavx2 -mfma -fPIC -shared -Iinclude -o <cache>/spur_jit-<digest>.{dll,so} src/spur_posix.c -lm
Sans compilateur, la lib embarquee dans le wheel (spur_jit.{dll,so}) est
utilisee telle quelle si elle existe.
"""
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

if sys.platform == "win32":
    _lib_name = "spur_jit.dll"
    _ext = "dll"
    _src_name = "spur.c"
else:
    _lib_name = "spur_jit.so"
    _ext = "so"
    _src_name = "spur_posix.c"
_legacy = os.path.join(_HERE, _lib_name)


def _content_digest():
    """SHA-256 (16 hex) over platform, flags and every source/header byte:
    the cached build is reused only while the inputs are identical."""
    h = hashlib.sha256(f"{platform.system()}-{platform.machine()}-"
                      f"{platform.python_version()}-jit-v1".encode())
    inc = os.path.join(_ROOT, "include")
    paths = [os.path.join(_ROOT, "src", _src_name)]
    if os.path.isdir(inc):
        paths += [os.path.join(inc, f) for f in sorted(os.listdir(inc))]
    for p in paths:
        h.update(os.path.basename(p).encode())
        if os.path.isfile(p):
            with open(p, "rb") as f:
                h.update(f.read())
    return h.hexdigest()[:16]


_DIGEST = _content_digest()
_dll_path = os.path.join(os.environ.get("SPUR_CACHE_DIR", _HERE),
                         f"spur_jit-{_DIGEST}.{_ext}")

if not os.path.exists(_dll_path):
    inc = os.path.join(_ROOT, "include")
    src = os.path.join(_ROOT, "src", _src_name)
    if shutil.which("gcc") is None and os.path.exists(_legacy):
        _dll_path = _legacy          # wheel embarquee, pas de compilateur
    else:
        # build into a unique temp name then rename: parallel processes
        # (pytest, subagents) may compile the same digest at once
        tmp = f"{_dll_path}.{os.getpid()}.tmp"
        cmd = (f"gcc -O2 -mavx2 -mfma -fPIC -shared -I{inc} "
               f"-o {tmp} {src} -lm")
        print(f"spur_jit {_DIGEST} absent, compilation automatique...\n  {cmd}")
        try:
            subprocess.check_call(cmd, shell=True)
            try:
                os.replace(tmp, _dll_path)
            except OSError:         # another process won the race: same build
                os.remove(tmp)
        except (subprocess.CalledProcessError, OSError) as e:
            if os.path.exists(_legacy):
                _dll_path = _legacy
            else:
                raise ImportError(
                    f"Echec compilation JIT ({e}). Installez gcc ou compilez "
                    f"manuellement :\n  {cmd}"
                ) from e

_dll = ctypes.CDLL(_dll_path)


class SpurIns(ctypes.Structure):
    _fields_ = [("op", ctypes.c_short), ("a", ctypes.c_short),
                ("b", ctypes.c_short), ("dst", ctypes.c_short),
                ("imm", ctypes.c_double)]


# opcodes (include/spur.h)
MOVI, ADDI, MULI, ADD, SUB, MUL, SUBI, BNZ, ACC = range(9)
GELU, ERF, TANH, LSE2, TANHA, TANHS, ERFA, ACCLSE, HALT = range(9, 18)
MP_LD, MP_ST, SIGMOID = 18, 19, 20

_dll.spur_map_build.restype = ctypes.c_int
_dll.spur_map_build.argtypes = [ctypes.POINTER(SpurIns), ctypes.c_int]
_dll.spur_map_exec.restype = None
_dll.spur_map_exec.argtypes = [ctypes.c_int, ctypes.c_void_p,
                               ctypes.c_void_p, ctypes.c_longlong]
_dll.spur_free.restype = None
_dll.spur_free.argtypes = [ctypes.c_int]


def compile_map(prog):
    """prog : liste de tuples (op,a,b,dst,imm) -> handle JIT."""
    arr = (SpurIns * len(prog))()
    for i, ins in enumerate(prog):
        arr[i] = SpurIns(*ins)
    h = _dll.spur_map_build(arr, len(prog))
    if h < 0:
        raise RuntimeError(f"spur_map_build a echoue ({h})")
    return h


def run_map(handle, ins, out):
    """out[i] = F(ins[0][i], ..., ins[3][i]). ins : sequence de 1 a 4 arrays."""
    arrays = [np.ascontiguousarray(a, dtype=np.float64) for a in ins]
    ptrs = (ctypes.c_void_p * 4)()
    for i, a in enumerate(arrays[:4]):
        ptrs[i] = a.ctypes.data
    _dll.spur_map_exec(handle, ctypes.cast(ptrs, ctypes.c_void_p),
                       out.ctypes.data, out.size)


def free(handle):
    _dll.spur_free(handle)
