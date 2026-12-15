
import json
import numpy as np
from sklearn.kernel_approximation import RBFSampler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from config import DATA_FOLDER, NUM_COLORS, SVM_PIXELS, SVM_RANDOM_FEATURES, RANDOM_SEED
from colorize import new_model_file, save_model, calibrate_temperature

NUM_RANDOM_FEATURES = SVM_RANDOM_FEATURES


def to_model(svm, rff, scaler, palette, C):
    coef = np.zeros((NUM_COLORS, svm.coef_.shape[1]))
    intercept = np.full(NUM_COLORS, -1e9)       # classes never seen in training can never win
    for i, c in enumerate(svm.classes_):
        coef[c] = svm.coef_[i]
        intercept[c] = svm.intercept_[i]
    model = new_model_file("svm", palette, {"C": C, "rff_components": NUM_RANDOM_FEATURES})
    model["scaler"] = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
    model["svm"] = {"coef": np.round(coef, 6).tolist(), "intercept": np.round(intercept, 6).tolist(),
                    "rff": {"W": np.round(rff.random_weights_, 6).tolist(),
                            "b": np.round(rff.random_offset_, 6).tolist()}}
    return model


if __name__ == "__main__":
    train = np.load(DATA_FOLDER / "train_pixels.npz")
    val = np.load(DATA_FOLDER / "validation_pixels.npz")
    palette = json.load(open(DATA_FOLDER / "palette.json"))["palette_ab"]
    X, y = train["X"][:SVM_PIXELS], train["y"][:SVM_PIXELS]   # rows are already in random order
    X_val, y_val = val["X"][:200000], val["y"][:200000]     # 200k validation pixels are plenty (and faster)

    scaler = StandardScaler().fit(X)
    Xs, Xs_val = scaler.transform(X), scaler.transform(X_val)
    rff = RBFSampler(gamma=1.0 / X.shape[1], n_components=NUM_RANDOM_FEATURES, random_state=RANDOM_SEED)
    Z, Z_val = rff.fit_transform(Xs), rff.transform(Xs_val)

    # tune C on a smaller part to save time, then train the final model on all SVM pixels
    best = None
    for C in [0.1, 1.0, 10.0]:
        svm = LinearSVC(C=C, dual=False, max_iter=3000).fit(Z[:30000], y[:30000])
        pred = svm.predict(Z_val)
        acc = accuracy_score(y_val, pred)
        f1 = f1_score(y_val, pred, average="macro", zero_division=0)
        print(f"C={C:5}  validation accuracy={acc:.4f}  macro F1={f1:.4f}")
        if best is None or f1 > best[0]:
            best = (f1, C)

    C = best[1]
    print(f"Best C: {C}. Training the final SVM on {len(y)} pixels (a few minutes) ...")
    svm = LinearSVC(C=C, dual=False, max_iter=3000).fit(Z, y)
    model = to_model(svm, rff, scaler, palette, C)
    model["soft"]["T"] = calibrate_temperature(model, X_val, y_val)
    print("Soft temperature:", round(model["soft"]["T"], 3))
    save_model(model, "svm")
