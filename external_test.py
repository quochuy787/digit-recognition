"""Robustness test on EXTERNAL images (not from the digits dataset).

Digits 0-9 are rendered with several fonts, random rotation and thickness at
200x200 px, then pushed through the same preprocessing as the GUI demo.
This simulates 'user-drawn / chosen' images and measures the domain gap.
"""
import warnings, json
warnings.filterwarnings("ignore")
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from PIL import Image, ImageDraw, ImageFont
from data_utils import image_to_8x8
from predict_image import load_models, predict_all

rng = np.random.default_rng(123)
fonts = [fm.findfont(fm.FontProperties(family=f, weight=w)) for f in ["DejaVu Sans", "DejaVu Serif", "DejaVu Sans Mono"] for w in ["normal", "bold"]]
models = load_models()
imgs, labels = [], []
for rep in range(20):
    for d in range(10):
        f = ImageFont.truetype(fonts[rng.integers(len(fonts))], int(rng.integers(110, 150)))
        im = Image.new("L", (200, 200), 255); dr = ImageDraw.Draw(im)
        dr.text((100, 100), str(d), font=f, fill=0, anchor="mm", stroke_width=int(rng.integers(0, 3)), stroke_fill=0)
        im = im.rotate(float(rng.uniform(-15, 15)), fillcolor=255)
        imgs.append(im); labels.append(d)
labels = np.array(labels)
vecs = np.array([image_to_8x8(i) for i in imgs])
out = {}
P = {}
for n, m in models.items():
    P[n] = m.predict(vecs); out[n] = float((P[n] == labels).mean())
    print(f"{n:12s} accuracy on {len(labels)} external images: {out[n]*100:.1f}%")
json.dump(out, open("external_results.json", "w"), indent=2)

# figure: original -> 8x8 -> predictions
fig, axs = plt.subplots(2, 10, figsize=(12, 3.2))
for d in range(10):
    i = d  # first rep
    axs[0, d].imshow(imgs[i], cmap="gray"); axs[0, d].axis("off")
    axs[1, d].imshow(vecs[i].reshape(8, 8), cmap="gray_r"); axs[1, d].axis("off")
    axs[1, d].set_title(f"K{P['KNN'][i]} S{P['SVM (RBF)'][i]} C{P['CNN (small)'][i]}", fontsize=8)
plt.suptitle("External test: rendered image (top) -> 8x8 input (bottom)  K=KNN S=SVM C=CNN", fontsize=10)
plt.tight_layout(); plt.savefig("figures/10_external_test.png", dpi=130); plt.close()
imgs[3].save("sample_digit.png")
