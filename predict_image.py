"""Function 4 - recognise a digit from an image file (png/jpg/bmp...).

Usage:  python predict_image.py path/to/digit.png
Works with dark-on-light or light-on-dark pictures of any size.
"""
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, joblib
from PIL import Image
from data_utils import image_to_8x8
from cnn_numpy import SmallCNN


def load_models():
    return {"KNN": joblib.load("models/knn.joblib"),
            "SVM (RBF)": joblib.load("models/svm.joblib"),
            "CNN (small)": SmallCNN.load("models/cnn.npz")}


def predict_all(vec, models):
    """Return {model_name: (label, confidence, probs[10])}."""
    out = {}
    for name, m in models.items():
        p = m.predict_proba(vec.reshape(1, -1))[0]
        out[name] = (int(p.argmax()), float(p.max()), p)
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python predict_image.py <image_file>")
    vec = image_to_8x8(Image.open(sys.argv[1]))
    print("8x8 input seen by the models:")
    for row in vec.reshape(8, 8):
        print("  " + " ".join("#" if v > .6 else "+" if v > .25 else "." for v in row))
    for name, (lab, conf, _) in predict_all(vec, load_models()).items():
        print(f"{name:12s} -> {lab}   (confidence {conf*100:.1f}%)")
