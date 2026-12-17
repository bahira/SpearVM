"""Byte-level BPE tokenizer: compression and encode throughput on the docs.

Run on CI for the timings; the roundtrip line must hold everywhere.
"""
import time
from pathlib import Path

from spur_math.tokenizer import ByteBPE

text = "".join(Path(p).read_text(errors="ignore")
               for p in sorted(Path("docs").glob("*.md")))
text = text[:20000] + Path("README.md").read_text(errors="ignore")[:10000]
data = text.encode()
t = time.perf_counter()
tok = ByteBPE.train(data, vocab_size=512)
t_train = time.perf_counter() - t
ids = tok.encode(text)
assert tok.decode(ids) == data, "roundtrip mismatch"
print(f"corpus {len(data)} B -> {tok.vocab_size} tokens, {len(ids)} ids "
      f"({len(data) / len(ids):.2f} B/token), train {t_train:.1f} s")

sample = text[:2000]
t = time.perf_counter()
sid = tok.encode(sample)
t_enc = time.perf_counter() - t
assert tok.decode(sid).decode() == sample
print(f"encode {len(sample)} B -> {len(sid)} ids in {t_enc * 1e3:.1f} ms "
      f"({len(sample) / t_enc / 1e3:.1f} kB/s)")
