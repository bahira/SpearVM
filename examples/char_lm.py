"""Character LM end-to-end on SpearVM: train, generate real tokens, finetune.

Corpus embedded: this repository's own documentation (no download). The model
is an MLP (one-hot context window -> GELU hidden -> vocabulary logits) trained
with the SpearVM kernels, sampled token by token, then finetuned on a second
text.

Usage:
    python examples/char_lm.py            # quick (CI friendly)
    python examples/char_lm.py --long     # more epochs
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spur_math.nn import Adam, SpearMLP, train_step  # noqa: E402

CTX = 12
HID = 128


def load_corpus(root):
    files = [os.path.join(root, "README.md"), os.path.join(root, "CHANGELOG.md"),
             os.path.join(root, "CHAMPIONS.md")] + sorted(glob.glob(os.path.join(root, "docs", "*.md")))
    parts = []
    for f in files:
        if os.path.exists(f):
            with open(f, encoding="utf-8", errors="replace") as fh:
                parts.append(fh.read())
    return "\n\n".join(parts)


def windows(data, ctx=CTX):
    """One training row per position: context on the left, next token target."""
    seq = [0] * ctx + list(data)
    xs = np.stack([seq[i:i + ctx] for i in range(len(data))])
    return xs, np.asarray(data, dtype=np.int64)


def onehot(batch, vocab):
    out = np.zeros((batch.shape[0], batch.shape[1] * vocab), dtype=np.float32)
    rows = np.arange(batch.shape[0])[:, None]
    cols = np.arange(batch.shape[1])[None, :] * vocab + batch
    out[rows, cols] = 1.0
    return out


def evaluate(net, X, y, vocab, batch=512):
    losses = []
    for i in range(0, len(X), batch):
        _, _, pres = net._forward(onehot(X[i:i + batch], vocab))
        Z = pres[-1].astype(np.float64)
        Z = Z - Z.max(axis=1, keepdims=True)
        logp = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
        losses.append(-logp[np.arange(len(Z)), y[i:i + batch]].mean())
    return float(np.mean(losses))


def train(net, opt, X, y, vocab, epochs, batch=128, seed=0, label=""):
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        order = rng.permutation(len(X))
        total = 0.0
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            total += train_step(net, opt, onehot(X[idx], vocab), y[idx]) * len(idx)
        print("  %s epoch %d  loss %.4f (bits/char %.2f)"
              % (label, ep + 1, total / len(X), total / len(X) / np.log(2)))


def generate(net, chars, seed_text, n_tokens=160, temperature=0.8, seed=0, ctx=CTX):
    rng = np.random.default_rng(seed)
    idx = {c: i for i, c in enumerate(chars)}
    V = len(chars)
    hist = [idx.get(c, 0) for c in (seed_text + "\n" * ctx)[-ctx:]]
    out = list(seed_text)
    for _ in range(n_tokens):
        logits = net.predict_logits(onehot(np.asarray([hist]), V))[0].astype(np.float64)
        logits /= temperature
        p = np.exp(logits - logits.max())
        p /= p.sum()
        tok = int(rng.choice(V, p=p))
        out.append(chars[tok])
        hist = (hist + [tok])[-ctx:]
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", action="store_true")
    args = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    text = load_corpus(root)
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = [stoi[c] for c in text]
    V = len(chars)
    X, y = windows(data)
    print("corpus: %d chars, vocab %d, window %d" % (len(data), V, CTX))

    net = SpearMLP([CTX * V, HID, V], seed=0)
    opt = Adam(net, lr=3e-3)
    epochs = 12 if args.long else 4
    print("== training ==")
    train(net, opt, X, y, V, epochs, label="train")

    print("== generated tokens (temperature 0.8) ==")
    print(generate(net, chars, "SpearVM ", n_tokens=240, seed=1))

    # finetune: pretrain on the README only, then adapt to the French technical doc
    readme = open(os.path.join(root, "README.md"), encoding="utf-8").read()
    french = open(os.path.join(root, "docs", "README-technical-original.md"), encoding="utf-8").read()
    Xa, ya = windows([stoi[c] for c in readme if c in stoi])
    Xb, yb = windows([stoi[c] for c in french if c in stoi])

    mini = SpearMLP([CTX * V, HID, V], seed=1)
    print("== pretraining on the README ==")
    train(mini, Adam(mini, lr=3e-3), Xa, ya, V, 4, label="A/README")
    before = evaluate(mini, Xb, yb, V)
    print("== finetuning on the French doc (loss on B before: %.4f) ==" % before)
    train(mini, Adam(mini, lr=1e-3), Xb, yb, V, 2, label="B/finetune")
    after = evaluate(mini, Xb, yb, V)
    print("loss on B: %.4f -> %.4f (%.0f%% lower)" % (before, after, 100 * (1 - after / before)))
    print(generate(mini, chars, "Les noyaux ", n_tokens=160, temperature=0.6, seed=2))


if __name__ == "__main__":
    main()
