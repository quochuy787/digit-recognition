# Handwritten Digit Recognition (8×8): KNN vs SVM vs small CNN

IT159 – Artificial Intelligence · Ho Chi Minh City International University (HCMIU)
**Author:** Nguyễn Quốc Huy – ITITIU24026

A complete handwritten-digit recognition system trained on the 8×8 scikit-learn `digits` dataset (1797 images, 10 classes). It compares three classifiers and includes an interactive demo where you **draw a digit with the mouse** or **open an image file**.

![Dataset samples](figures/01_samples.png)

## Features
| ID | Function | How to run |
|---|---|---|
| F1 | Data exploration (samples, class balance, PCA) | `python train.py` |
| F2 | Training: KNN, SVM (RBF), small CNN with hyper-parameter search | `python train.py` |
| F3 | Evaluation: accuracy/precision/recall/F1, confusion matrices, timing | `python train.py` |
| F4 | Recognise a digit from any image file | `python predict_image.py sample_digit.png` |
| F5 | Interactive drawing demo (GUI) | `python demo_gui.py` |

The CNN is written **from scratch in NumPy** (no PyTorch/TensorFlow needed); its gradients were checked against numerical differentiation.

## Results (360 test images, stratified 80/20 split, seed 42)
| Model | Accuracy | F1 (macro) | Errors |
|---|---|---|---|
| KNN (k=1) | 98.61 % | 98.59 % | 5 |
| SVM (RBF, C=10) | 99.44 % | 99.44 % | 2 |
| Small CNN | 99.44 % | 99.43 % | 2 |

On 200 *external* images (computer fonts, not real handwriting; `external_test.py`) accuracy drops to about 75–84 %, which shows a domain gap between the dataset and new images. See the report for the analysis.

![Confusion matrices](figures/04_confusion_matrices.png)

## Installation
Requires Python 3.9+.
```
pip install -r requirements.txt
```
The GUI uses Tkinter (included with Python on Windows/macOS; on Ubuntu: `sudo apt install python3-tk`).

## Usage
```
python train.py                           # train + evaluate, creates models/, figures/, results.json
python predict_image.py sample_digit.png  # predict from an image file
python demo_gui.py                        # draw / open image / random test digit
python external_test.py                   # robustness test on outside images
```
**Demo tips:** draw one digit per try, with thick strokes filling most of the canvas. The window shows the 8×8 image the models actually see and the prediction + confidence of each model.

## Project structure
```
data_utils.py      dataset loading, image → 8×8 preprocessing
cnn_numpy.py       small CNN from scratch (forward, backward, Adam)
train.py           F1–F3: explore, train, evaluate, save models and figures
predict_image.py   F4: predict from an image file
demo_gui.py        F5: Tkinter drawing demo
external_test.py   robustness test on external images
make_demo_figure.py  figure of the demo pipeline
models/  figures/  results.json
```

## Troubleshooting
- **`paging file is too small` / `MemoryError` on Windows while running `train.py`:** parallel search uses too much memory. In `train.py` change both `n_jobs=-1` to `n_jobs=1`.
- **`No module named tkinter`:** install Tkinter (see Installation), or use `predict_image.py` instead of the GUI.
- **Models fail to load after changing scikit-learn version:** re-run `python train.py` to regenerate `models/`.

## References
- Alpaydin & Kaynak, Optical Recognition of Handwritten Digits, UCI ML Repository.
- Cover & Hart (1967), Cortes & Vapnik (1995), LeCun et al. (1998), Pedregosa et al. (2011), Kingma & Ba (2015).
