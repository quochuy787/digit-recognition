"""Train + evaluate KNN, SVM and a small CNN on the 8x8 digits dataset.

Run:  python train.py
Outputs: models/*.joblib|npz, figures/*.png, results.json
"""
import json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay,
                             precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from data_utils import load_data, SEED
from cnn_numpy import SmallCNN

np.random.seed(SEED)
X_tr, X_te, y_tr, y_te = load_data()
results = {}

# ------------------------------------------------------------------ F1: explore data
digits = load_digits()
fig, axs = plt.subplots(4, 10, figsize=(11, 4.8))
for d in range(10):
    imgs = digits.images[digits.target == d][:4]
    for r in range(4):
        axs[r, d].imshow(imgs[r], cmap="gray_r"); axs[r, d].axis("off")
        if r == 0: axs[r, d].set_title(str(d), fontsize=13)
plt.suptitle("Dataset samples: 8x8 handwritten digits (4 per class)")
plt.tight_layout(); plt.savefig("figures/01_samples.png", dpi=130); plt.close()

cnt = np.bincount(digits.target)
plt.figure(figsize=(6, 3.2)); plt.bar(range(10), cnt, color="#2563eb")
plt.xticks(range(10)); plt.xlabel("Digit class"); plt.ylabel("Images")
plt.title("Class distribution (1797 images)"); plt.tight_layout()
plt.savefig("figures/02_class_distribution.png", dpi=130); plt.close()

pca = PCA(2).fit(digits.data)
P = pca.transform(digits.data)
plt.figure(figsize=(6.4, 5))
sc = plt.scatter(P[:, 0], P[:, 1], c=digits.target, cmap="tab10", s=8)
plt.legend(*sc.legend_elements(), title="Digit", ncol=2, fontsize=8, loc="best")
plt.title("PCA 2-D projection of the 64-D pixel space"); plt.tight_layout()
plt.savefig("figures/03_pca.png", dpi=130); plt.close()
results["data"] = {"n_total": int(len(digits.target)), "n_train": int(len(y_tr)),
                   "n_test": int(len(y_te)), "pca_var_2d": float(pca.explained_variance_ratio_.sum())}

# ------------------------------------------------------------------ F2: train models
def timed_predict(model, X):
    t = time.perf_counter(); p = model.predict(X); return p, (time.perf_counter() - t) / len(X) * 1000

print("[KNN] grid search ...")
t = time.perf_counter()
knn_gs = GridSearchCV(KNeighborsClassifier(),
                      {"n_neighbors": [1, 2, 3, 4, 5, 7, 9, 11], "weights": ["uniform", "distance"]},
                      cv=5, n_jobs=1).fit(X_tr, y_tr)
knn = knn_gs.best_estimator_
knn_time = time.perf_counter() - t
print("   best:", knn_gs.best_params_, f"cv={knn_gs.best_score_:.4f}")

print("[SVM] grid search ...")
t = time.perf_counter()
svm_gs = GridSearchCV(SVC(kernel="rbf", probability=True, random_state=SEED),
                      {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.03, 0.1]},
                      cv=5, n_jobs=1).fit(X_tr, y_tr)
svm = svm_gs.best_estimator_
svm_time = time.perf_counter() - t
print("   best:", svm_gs.best_params_, f"cv={svm_gs.best_score_:.4f}")

print("[CNN] training ...")
t = time.perf_counter()
cnn = SmallCNN(epochs=40, seed=SEED).fit(X_tr, y_tr, X_te, y_te)
cnn_time = time.perf_counter() - t

models = {"KNN": (knn, knn_time, knn_gs.best_params_, knn_gs.best_score_),
          "SVM (RBF)": (svm, svm_time, svm_gs.best_params_, svm_gs.best_score_),
          "CNN (small)": (cnn, cnn_time, {"filters": 12, "hidden": 64, "epochs": 40}, None)}

# ------------------------------------------------------------------ F3: evaluate
preds = {}
for name, (m, tt, params, cv) in models.items():
    p, ms = timed_predict(m, X_te)
    preds[name] = p
    pr, rc, f1, _ = precision_recall_fscore_support(y_te, p, average="macro")
    results[name] = {"test_accuracy": float(accuracy_score(y_te, p)), "precision": float(pr),
                     "recall": float(rc), "f1": float(f1), "train_time_s": float(tt),
                     "predict_ms_per_img": float(ms), "params": {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in params.items()},
                     "cv_accuracy": None if cv is None else float(cv)}
    print(f"{name:12s} acc={results[name]['test_accuracy']:.4f}  f1={f1:.4f}  train={tt:.1f}s  {ms:.3f} ms/img")
    print(classification_report(y_te, p, digits=3))

# 5-fold CV on the whole dataset (robustness of estimate)
Xall = np.vstack([X_tr, X_te]); yall = np.concatenate([y_tr, y_te])
for name in ["KNN", "SVM (RBF)"]:
    s = cross_val_score(models[name][0], Xall, yall, cv=5)
    results[name]["cv5_full_mean"] = float(s.mean()); results[name]["cv5_full_std"] = float(s.std())

# confusion matrices
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, (name, p) in zip(axs, preds.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_te, p)).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name}  (acc {results[name]['test_accuracy']*100:.2f}%)")
plt.tight_layout(); plt.savefig("figures/04_confusion_matrices.png", dpi=130); plt.close()

# comparison bars
names = list(models); accs = [results[n]["test_accuracy"] * 100 for n in names]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
bars = axs[0].bar(names, accs, color=["#f59e0b", "#2563eb", "#10b981"])
axs[0].set_ylim(90, 100.5); axs[0].set_ylabel("Test accuracy (%)"); axs[0].set_title("Accuracy")
for b, a in zip(bars, accs): axs[0].text(b.get_x() + b.get_width() / 2, a + 0.1, f"{a:.2f}", ha="center")
axs[1].bar(names, [results[n]["predict_ms_per_img"] for n in names], color=["#f59e0b", "#2563eb", "#10b981"])
axs[1].set_ylabel("ms / image"); axs[1].set_title("Inference time")
plt.tight_layout(); plt.savefig("figures/05_model_comparison.png", dpi=130); plt.close()

# CNN learning curve
fig, ax = plt.subplots(figsize=(6.4, 3.6)); ax2 = ax.twinx()
ax.plot(cnn.history["loss"], color="#ef4444", label="train loss"); ax.set_ylabel("loss", color="#ef4444")
ax2.plot(np.array(cnn.history["val_acc"]) * 100, color="#10b981", label="test acc"); ax2.set_ylabel("accuracy (%)", color="#10b981")
ax.set_xlabel("epoch"); plt.title("CNN learning curve"); plt.tight_layout()
plt.savefig("figures/06_cnn_curve.png", dpi=130); plt.close()

# KNN: k vs accuracy
ks = list(range(1, 16)); ka = [cross_val_score(KNeighborsClassifier(k, weights="distance"), X_tr, y_tr, cv=5).mean() * 100 for k in ks]
plt.figure(figsize=(6, 3.4)); plt.plot(ks, ka, "o-", color="#f59e0b")
plt.xlabel("k"); plt.ylabel("5-fold CV accuracy (%)"); plt.title("KNN: effect of k"); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig("figures/07_knn_k.png", dpi=130); plt.close()

# errors of the best model
best = max(names, key=lambda n: results[n]["test_accuracy"])
wrong = np.where(preds[best] != y_te)[0][:10]
if len(wrong):
    fig, axs = plt.subplots(1, len(wrong), figsize=(1.5 * len(wrong), 2))
    axs = np.atleast_1d(axs)
    for ax, i in zip(axs, wrong):
        ax.imshow(X_te[i].reshape(8, 8), cmap="gray_r"); ax.axis("off")
        ax.set_title(f"T:{y_te[i]} P:{preds[best][i]}", fontsize=9)
    plt.suptitle(f"Misclassified test images ({best})", fontsize=10); plt.tight_layout()
    plt.savefig("figures/08_errors.png", dpi=130); plt.close()

# CNN filters
Wc = cnn.p["Wc"].T.reshape(-1, 3, 3)
fig, axs = plt.subplots(2, 6, figsize=(7, 2.9))
for ax, w in zip(axs.ravel(), Wc):
    ax.imshow(w, cmap="RdBu", vmin=-abs(w).max(), vmax=abs(w).max()); ax.axis("off")
plt.suptitle("Learned 3x3 convolution filters"); plt.tight_layout()
plt.savefig("figures/09_cnn_filters.png", dpi=130); plt.close()

# ------------------------------------------------------------------ save
joblib.dump(knn, "models/knn.joblib"); joblib.dump(svm, "models/svm.joblib"); cnn.save("models/cnn.npz")
results["best_model"] = best
json.dump(results, open("results.json", "w"), indent=2)
print("\nSaved models/, figures/, results.json  | best:", best)
