"""Data loading + image preprocessing shared by training and demos."""
import numpy as np
from PIL import Image, ImageOps
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 42


def load_data(test_size=0.2):
    """Return X_train, X_test, y_train, y_test with pixels scaled to [0, 1].

    The sklearn `digits` set has 1797 images of 8x8 pixels (values 0..16),
    10 classes (0-9), ~180 images per class.
    """
    d = load_digits()
    X = d.data / 16.0                      # (1797, 64) in [0,1]
    y = d.target
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)


def image_to_8x8(img, size=8, fit=8):
    """Convert ANY picture / canvas drawing to a (64,) vector like the digits set.

    Steps: grayscale -> make digit bright on dark background -> crop tight
    bounding box -> pad to square -> resize to `fit`x`fit` (area averaging)
    -> place inside size x size -> scale to [0, 1].
    Mimics how the original dataset was produced (bounding box + block average).
    """
    g = ImageOps.grayscale(img).convert("L")
    a = np.asarray(g, dtype=np.float32)
    # background polarity: if the border is brighter than the centre, invert
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]).mean()
    if border > a.mean():
        a = 255.0 - a
    a -= a.min()
    if a.max() > 0:
        a /= a.max()
    mask = a > 0.25
    if not mask.any():                      # blank canvas
        return np.zeros(size * size, dtype=np.float32)
    ys, xs = np.where(mask)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape
    s = max(h, w)
    sq = np.zeros((s, s), dtype=np.float32)
    sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = a
    small = Image.fromarray((sq * 255).astype(np.uint8)).resize((fit, fit), Image.BOX)
    small = np.asarray(small, dtype=np.float32) / 255.0
    out = np.zeros((size, size), dtype=np.float32)
    off = (size - fit) // 2
    out[off:off + fit, off:off + fit] = small
    if out.max() > 0:
        out /= out.max()
    return out.reshape(-1)


def load_image_file(path):
    return image_to_8x8(Image.open(path))
