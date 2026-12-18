"""Function 5 - interactive demo: draw a digit with the mouse OR open an image.

Run:  python demo_gui.py
Left-drag = draw | Predict | Clear | Open image... | Random test digit
Shows the 8x8 image the models actually see + the probability bars of 3 models.
"""
import warnings
warnings.filterwarnings("ignore")
import tkinter as tk
from tkinter import filedialog
import numpy as np
from PIL import Image, ImageDraw, ImageTk
from sklearn.datasets import load_digits
from data_utils import image_to_8x8
from predict_image import load_models, predict_all

CANVAS = 280
COLORS = {"KNN": "#f59e0b", "SVM (RBF)": "#2563eb", "CNN (small)": "#10b981"}


class App:
    def __init__(self, root):
        self.root = root
        root.title("Handwritten Digit Recognition (8x8) - KNN / SVM / CNN")
        self.models = load_models()
        self.digits = load_digits()
        self.img = Image.new("L", (CANVAS, CANVAS), 0)       # white pen on black
        self.draw = ImageDraw.Draw(self.img)
        left = tk.Frame(root); left.grid(row=0, column=0, padx=10, pady=10)
        tk.Label(left, text="Draw a digit (0-9) here", font=("Arial", 11, "bold")).pack()
        self.cv = tk.Canvas(left, width=CANVAS, height=CANVAS, bg="black", cursor="cross")
        self.cv.pack()
        self.cv.bind("<B1-Motion>", self.on_draw); self.cv.bind("<ButtonRelease-1>", lambda e: self.predict())
        bar = tk.Frame(left); bar.pack(pady=6)
        for txt, cmd in [("Predict", self.predict), ("Clear", self.clear),
                         ("Open image...", self.open_image), ("Random test digit", self.random_digit)]:
            tk.Button(bar, text=txt, command=cmd).pack(side="left", padx=3)
        right = tk.Frame(root); right.grid(row=0, column=1, padx=10, pady=10, sticky="n")
        tk.Label(right, text="What the models see (8x8)", font=("Arial", 11, "bold")).pack()
        self.small = tk.Label(right); self.small.pack(pady=4)
        self.result = tk.Canvas(right, width=330, height=190, bg="white", highlightthickness=0)
        self.result.pack(pady=6)
        self.chart = tk.Canvas(right, width=330, height=140, bg="white", highlightthickness=1)
        self.chart.pack()
        self.preview = False
        self.clear()

    def on_draw(self, e, r=11):
        if self.preview:                       # first stroke after opening an image -> fresh canvas
            self.clear(); self.preview = False
        self.cv.create_oval(e.x - r, e.y - r, e.x + r, e.y + r, fill="white", outline="white")
        self.draw.ellipse([e.x - r, e.y - r, e.x + r, e.y + r], fill=255)

    def clear(self):
        self.cv.delete("all"); self.draw.rectangle([0, 0, CANVAS, CANVAS], fill=0)
        self.result.delete("all"); self.chart.delete("all")
        self.result.create_text(165, 90, text="Draw a digit to start", fill="gray", font=("Arial", 12))
        self.show_small(np.zeros(64))

    def show_small(self, vec):
        a = (255 - vec.reshape(8, 8) * 255).astype(np.uint8)
        self.tkimg = ImageTk.PhotoImage(Image.fromarray(a).resize((128, 128), Image.NEAREST))
        self.small.config(image=self.tkimg)

    def run(self, vec):
        self.show_small(vec)
        res = predict_all(vec, self.models)
        self.result.delete("all"); self.chart.delete("all")
        for i, (name, (lab, conf, probs)) in enumerate(res.items()):
            y = 8 + i * 58
            self.result.create_rectangle(4, y, 326, y + 52, outline=COLORS[name], width=2)
            self.result.create_text(12, y + 26, anchor="w", text=name, fill=COLORS[name], font=("Arial", 11, "bold"))
            self.result.create_text(190, y + 26, text=str(lab), font=("Arial", 30, "bold"))
            self.result.create_text(318, y + 26, anchor="e", text=f"{conf*100:.0f}%", font=("Arial", 12))
        probs = res["SVM (RBF)"][2]                    # probability bars of the SVM
        self.chart.create_text(4, 4, anchor="nw", text="SVM probability per digit", font=("Arial", 8))
        for d in range(10):
            x = 12 + d * 31; h = probs[d] * 90
            self.chart.create_rectangle(x, 118 - h, x + 22, 118, fill=COLORS["SVM (RBF)"], outline="")
            self.chart.create_text(x + 11, 128, text=str(d), font=("Arial", 9))

    def predict(self):
        if np.asarray(self.img).max() == 0: return
        self.run(image_to_8x8(self.img))

    def open_image(self):
        p = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.gif")])
        if not p: return
        im = Image.open(p).convert("L"); self.run(image_to_8x8(im))
        prev = ImageTk.PhotoImage(im.resize((CANVAS, CANVAS))); self.prev = prev
        self.cv.delete("all"); self.cv.create_image(0, 0, anchor="nw", image=prev); self.preview = True

    def random_digit(self):
        i = np.random.randint(len(self.digits.target)); vec = self.digits.data[i] / 16.0
        big = Image.fromarray((vec.reshape(8, 8) * 255).astype(np.uint8)).resize((CANVAS, CANVAS), Image.NEAREST)
        self.prev = ImageTk.PhotoImage(big); self.cv.delete("all"); self.cv.create_image(0, 0, anchor="nw", image=self.prev)
        self.run(vec); self.cv.create_text(8, 8, anchor="nw", fill="yellow", text=f"true label: {self.digits.target[i]}"); self.preview = True


if __name__ == "__main__":
    root = tk.Tk(); App(root); root.mainloop()
