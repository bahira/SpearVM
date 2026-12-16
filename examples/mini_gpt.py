"""Mini GPT end-to-end on SpearVM: train, generate real tokens, checkpoint,
reload and finetune - CPU only, every heavy op in the SpearVM kernels.

The corpus is this repository's own documentation (no download).
    python examples/mini_gpt.py          # quick run (CI friendly)
    python examples/mini_gpt.py --long   # more steps
"""
import argparse
import glob
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spur_math.transformer import Adam, MiniGPT, train_step  # noqa: E402

CTX, D, HEADS, HIDDEN = 24, 64, 4, 128


def load_text(root):
    files = [os.path.join(root, "README.md"), os.path.join(root, "CHANGELOG.md")]
    files += sorted(glob.glob(os.path.join(root, "docs", "*.md")))
    parts = []
    for f in files:
        if os.path.exists(f):
            with open(f, encoding="utf-8", errors="replace") as fh:
                parts.append(fh.read())
    return "\n\n".join(parts)


def windows(data, ctx):
    """GPT-style: every position predicts the next token."""
    seq = np.concatenate([np.zeros(ctx, np.int64), data])
    X = np.stack([seq[i:i + ctx] for i in range(len(data))])
    y = np.stack([seq[i + 1:i + 1 + ctx] for i in range(len(data))])
    return X, y


def run(model, opt, X, y, steps, batch, rng, label):
    for it in range(steps):
        sel = rng.integers(0, len(X), batch)
        loss = train_step(model, opt, X[sel], y[sel])
        if it % max(1, steps // 5) == steps // 5 - 1:
            print("  %s step %3d  loss %.4f" % (label, it + 1, loss))
    return loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", action="store_true")
    args = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rng = np.random.default_rng(0)

    text = load_text(root)
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=np.int64)
    X, y = windows(data, CTX)
    print("corpus: %d chars, vocab %d, context %d" % (len(data), len(chars), CTX))

    m = MiniGPT(vocab=len(chars), ctx=CTX, d=D, heads=HEADS, hidden=HIDDEN, seed=0)
    m.chars = chars
    opt = Adam(m, lr=3e-3)
    print("== training ==")
    run(m, opt, X, y, 600 if args.long else 100, 64 if args.long else 32, rng, "train")

    print("== generated tokens (temperature 0.8) ==")
    print(m.generate("SpearVM ", n_tokens=240, temperature=0.8, seed=1))

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "mini_gpt.npz")
        m.save(path)
        m2 = MiniGPT.load(path)
        same = np.array_equal(m.predict_logits(X[:8]), m2.predict_logits(X[:8]))
        print("== checkpoint: saved, reloaded, logits identical =", same, "==")
        assert same

        # finetune the reloaded model on a single document
        ft = open(os.path.join(root, "docs", "USECASES.md"), encoding="utf-8").read()
        d2 = np.array([stoi[c] for c in ft if c in stoi], dtype=np.int64)
        X2, y2 = windows(d2, CTX)
        before = m2.loss_and_grads(X2, y2)[0]
        run(m2, Adam(m2, lr=1e-3), X2, y2, 120 if args.long else 40, 64, rng, "finetune")
        after = m2.loss_and_grads(X2, y2)[0]
        print("== finetune loss on the new doc: %.4f -> %.4f (%.0f%% lower) =="
              % (before, after, 100 * (1 - after / before)))
        print(m2.generate("Les noyaux ", n_tokens=160, temperature=0.6, seed=2))


if __name__ == "__main__":
    main()
