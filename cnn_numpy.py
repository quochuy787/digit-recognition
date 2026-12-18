"""A small CNN written from scratch with NumPy (no PyTorch/TensorFlow needed).

Architecture (input 1x8x8):
    Conv 3x3, 12 filters, padding=1 -> ReLU -> MaxPool 2x2 -> Flatten(192)
    -> Dense 64 -> ReLU -> Dropout -> Dense 10 -> Softmax
Optimiser: Adam. Loss: cross-entropy. Augmentation: random shift of +-1 pixel.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class SmallCNN:
    def __init__(self, filters=12, hidden=64, lr=0.003, epochs=40, batch=32,
                 dropout=0.25, augment=True, seed=0):
        self.F, self.H, self.lr, self.epochs = filters, hidden, lr, epochs
        self.batch, self.dropout, self.augment = batch, dropout, augment
        self.rng = np.random.default_rng(seed)
        r = self.rng
        self.p = {
            "Wc": r.normal(0, np.sqrt(2 / 9), (9, filters)), "bc": np.zeros(filters),
            "W1": r.normal(0, np.sqrt(2 / (filters * 16)), (filters * 16, hidden)), "b1": np.zeros(hidden),
            "W2": r.normal(0, np.sqrt(2 / hidden), (hidden, 10)), "b2": np.zeros(10),
        }
        self.history = {"loss": [], "val_acc": []}

    # ---------- forward / backward ----------
    def _forward(self, X, train=False):
        N = X.shape[0]
        x = X.reshape(N, 8, 8)
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        patches = sliding_window_view(xp, (3, 3), axis=(1, 2)).reshape(N, 8, 8, 9)
        z = patches @ self.p["Wc"] + self.p["bc"]                 # (N,8,8,F)
        a = np.maximum(z, 0)
        a4 = a.reshape(N, 4, 2, 4, 2, self.F)
        pooled = a4.max(axis=(2, 4))                               # (N,4,4,F)
        flat = pooled.reshape(N, -1)
        h = np.maximum(flat @ self.p["W1"] + self.p["b1"], 0)
        mask = None
        if train and self.dropout > 0:
            mask = (self.rng.random(h.shape) > self.dropout) / (1 - self.dropout)
            h = h * mask
        logits = h @ self.p["W2"] + self.p["b2"]
        cache = (patches, z, a4, pooled, flat, h, mask)
        return logits, cache

    @staticmethod
    def _softmax(l):
        e = np.exp(l - l.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def _backward(self, probs, y, cache):
        patches, z, a4, pooled, flat, h, mask = cache
        N = probs.shape[0]
        d = probs.copy()
        d[np.arange(N), y] -= 1
        d /= N
        g = {}
        g["W2"] = h.T @ d
        g["b2"] = d.sum(0)
        dh = d @ self.p["W2"].T
        if mask is not None:
            dh = dh * mask
        dh = dh * (h > 0)
        g["W1"] = flat.T @ dh
        g["b1"] = dh.sum(0)
        dflat = (dh @ self.p["W1"].T).reshape(N, 4, 4, self.F)
        # max-pool backward
        m = (a4 == pooled[:, :, None, :, None, :])
        m = m / m.sum(axis=(2, 4), keepdims=True)                  # split ties
        da = m * dflat[:, :, None, :, None, :]
        da = da.reshape(N, 8, 8, self.F)
        dz = da * (z > 0)
        g["Wc"] = patches.reshape(-1, 9).T @ dz.reshape(-1, self.F)
        g["bc"] = dz.sum(axis=(0, 1, 2))
        return g

    # ---------- training ----------
    def _shift(self, X):
        out = np.empty_like(X)
        for i in range(len(X)):
            dx, dy = self.rng.integers(-1, 2, 2)
            out[i] = np.roll(np.roll(X[i].reshape(8, 8), dy, 0), dx, 1).reshape(-1)
        return out

    def fit(self, X, y, X_val=None, y_val=None, verbose=True):
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v = {k: np.zeros_like(v) for k, v in self.p.items()}
        t = 0
        n = len(X)
        for ep in range(self.epochs):
            idx = self.rng.permutation(n)
            lr_t = self.lr * (0.5 * (1 + np.cos(np.pi * ep / self.epochs)) * 0.95 + 0.05)  # cosine decay
            tot = 0.0
            for s in range(0, n, self.batch):
                b = idx[s:s + self.batch]
                xb = self._shift(X[b]) if self.augment else X[b]
                logits, cache = self._forward(xb, train=True)
                probs = self._softmax(logits)
                tot += -np.log(probs[np.arange(len(b)), y[b]] + 1e-9).sum()
                g = self._backward(probs, y[b], cache)
                t += 1
                for k in self.p:
                    m[k] = 0.9 * m[k] + 0.1 * g[k]
                    v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
                    mh, vh = m[k] / (1 - 0.9 ** t), v[k] / (1 - 0.999 ** t)
                    self.p[k] -= lr_t * mh / (np.sqrt(vh) + 1e-8)
            self.history["loss"].append(tot / n)
            if X_val is not None:
                self.history["val_acc"].append(float((self.predict(X_val) == y_val).mean()))
            if verbose and (ep % 5 == 0 or ep == self.epochs - 1):
                va = self.history["val_acc"][-1] if X_val is not None else float("nan")
                print(f"  epoch {ep + 1:3d}/{self.epochs}  loss={tot / n:.4f}  val_acc={va:.4f}")
        return self

    def predict_proba(self, X):
        logits, _ = self._forward(np.atleast_2d(X), train=False)
        return self._softmax(logits)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def save(self, path):
        np.savez(path, **self.p, F=self.F, H=self.H)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        net = cls(filters=int(d["F"]), hidden=int(d["H"]))
        net.p = {k: d[k] for k in net.p}
        return net
