"""Real-model validation of the GGUF sidecar + llama.cpp throughput.

    python examples/bench_real_model.py model.gguf [path/to/llama-cli]

Packs the model with the lossless sidecar, rebuilds it and asserts the
sha256 matches. With llama-cli it then generates 32 tokens at temperature 0
from the original and from the rebuilt file, checks that both texts are
identical and prints tokens/s for each - the rebuilt file must run exactly
like the original.
"""
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

from spur_math.gguf import read_gguf
from spur_math.gguf_sidecar import pack, unpack
from spur_math.safetensors import load_safetensors, save_safetensors
from spur_math.xnt import load_xnt, save_xnt

_N = 32
_PROMPT = "The capital of France is"
_NOISE = re.compile(r"(tokens per second|eval time|load time|sampling time|"
                    r"llama_|load_tensors|print_info|ggml_|build:|"
                    r"\d+\.\d+ t/s|^>\s*$|Exiting)")


def run_llama(cli, model):
    t = time.perf_counter()
    p = subprocess.run([cli, "-m", model, "-p", _PROMPT, "-n", str(_N),
                        "--temp", "0", "-t", "1", "--seed", "1"],
                       capture_output=True, text=True, timeout=900)
    dt = time.perf_counter() - t
    text = "\n".join(l for l in p.stdout.splitlines() if not _NOISE.search(l))
    m = re.findall(r"([0-9.]+) tokens per second", p.stdout + p.stderr)
    return text, (float(m[-1]) if m else _N / dt), p.returncode


def _gen_tail(text):
    """Only the continuation after the prompt: the banner (model path, build)
    differs by construction between the original and the rebuilt file."""
    i = text.rfind(_PROMPT)
    tail = text[i + len(_PROMPT):] if i >= 0 else text
    return "\n".join(l for l in tail.splitlines() if not _NOISE.search(l))


def _same(a, b):
    """Exact tensor-by-tensor equality (dtype, shape, values)."""
    assert set(a) == set(b), set(a) ^ set(b)
    for k, v in a.items():
        assert b[k].dtype == v.dtype and b[k].shape == v.shape, k
        assert np.array_equal(np.asarray(b[k]), v), k


gguf = sys.argv[1]
cli = sys.argv[2] if len(sys.argv) > 2 else None
st = pack(gguf)
print(f"sidecar: {st['gguf_size']} B -> {st['sidecar_size']} B "
      f"(ratio {st['ratio']:.4f}), bf16 tensors compressed {st['bf16_compressed']}")
with tempfile.TemporaryDirectory() as d:
    rebuilt = os.path.join(d, "rebuilt.gguf")
    out = unpack(st["path"], rebuilt)
    orig_sha = hashlib.sha256(open(gguf, "rb").read()).hexdigest()
    ok = out["sha256"] == orig_sha
    print(f"rebuild sha256 ok: {ok}")
    assert ok
    try:
        meta, tens = read_gguf(gguf)
        n = sum(int(np.prod(t.shape)) for t in tens.values())
        sw = sum(float(np.abs(t).sum()) for t in tens.values())
        print(f"read_gguf: {len(tens)} tensors, {n} elements, sum|w| {sw:.3f}")
        st_path = os.path.join(d, "model.safetensors")
        save_safetensors(st_path, tens, metadata={"source": os.path.basename(gguf)})
        back, st_meta = load_safetensors(st_path)
        assert st_meta["source"] == os.path.basename(gguf)
        _same(tens, back)
        print(f"safetensors: {os.path.getsize(st_path)} B, "
              f"{len(back)} tensors round-trip exact")
        xnt_path = os.path.join(d, "model.xnt")
        save_xnt(xnt_path, tens, shard="qwen")
        back2, shard = load_xnt(xnt_path, verify=True)
        assert shard == "qwen"
        _same(tens, back2)
        print(f"xnt: {os.path.getsize(xnt_path)} B, "
              f"{len(back2)} tensors round-trip exact (sha256 verified)")
    except ValueError as exc:
        print(f"read_gguf refused: {exc}")
    if cli:
        t0, s0, rc0 = run_llama(cli, gguf)
        t1, s1, rc1 = run_llama(cli, rebuilt)
        g0, g1 = _gen_tail(t0), _gen_tail(t1)
        print(f"llama-cli exit {rc0}/{rc1}  identical text: {g0 == g1}")
        if g0 != g1:
            import difflib
            print("\n".join(difflib.unified_diff(g0.splitlines(), g1.splitlines(),
                                                "original", "rebuilt", lineterm="")))
        assert g0 == g1, "the rebuilt GGUF does not generate like the original"
        print(f"tokens/s: original {s0:.2f}  rebuilt {s1:.2f}  ({_N} tokens)")
        print(f"generated tail: {g0.strip()[-90:]!r}")
