"""Creates figures/11_demo_pipeline.png: what the demo shows for one drawn digit
(same pipeline as demo_gui.py: canvas -> 8x8 -> 3 models). Useful for report/slides."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from data_utils import image_to_8x8
from predict_image import load_models, predict_all
img = Image.open("sample_digit.png"); vec = image_to_8x8(img); res = predict_all(vec, load_models())
fig = plt.figure(figsize=(11, 3.4))
a = fig.add_subplot(1, 3, 1); a.imshow(img, cmap="gray"); a.set_title("1) Input image / canvas"); a.axis("off")
b = fig.add_subplot(1, 3, 2); b.imshow(vec.reshape(8, 8), cmap="gray_r"); b.set_title("2) Pre-processed 8x8"); b.axis("off")
c = fig.add_subplot(1, 3, 3); w = .27
for i, (n, col) in enumerate(zip(res, ["#f59e0b", "#2563eb", "#10b981"])):
    c.bar(np.arange(10) + (i - 1) * w, res[n][2], w, label=f"{n}: {res[n][0]} ({res[n][1]*100:.0f}%)", color=col)
c.set_xticks(range(10)); c.set_title("3) Probability per digit"); c.legend(fontsize=8)
plt.tight_layout(); plt.savefig("figures/11_demo_pipeline.png", dpi=130)
