# Handwritten Digit Recognition (8x8) - KNN vs SVM vs small CNN
IT159 Artificial Intelligence - HCMIU - group project

## Setup
```
pip install -r requirements.txt
```
## Run (in this order)
| Step | Command | Function |
|---|---|---|
| 1 | `python train.py` | F1 data exploration, F2 training (KNN/SVM/CNN), F3 evaluation -> `figures/`, `models/`, `results.json` |
| 2 | `python predict_image.py sample_digit.png` | F4 recognise a digit from any image file |
| 3 | `python demo_gui.py` | F5 interactive demo: draw with the mouse / open image / random test digit |
| 4 | `python external_test.py` | extra: robustness on images from outside the dataset |

## Files
- `data_utils.py` - dataset loading, image -> 8x8 preprocessing
- `cnn_numpy.py` - small CNN implemented from scratch in NumPy (gradient-checked)
- `train.py`, `predict_image.py`, `demo_gui.py`, `external_test.py`, `make_demo_figure.py`
# digit-recognition
