

import json
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

from config import DATA_FOLDER, NUM_COLORS
from colorize import new_model_file, save_model, calibrate_temperature


def to_model(nb, scaler, pca, palette, var_smoothing):
    # classes that never appeared in training get prior "minus infinity"
    num_features = nb.theta_.shape[1]
    log_prior = np.full(NUM_COLORS, -1e9)
    mean = np.zeros((NUM_COLORS, num_features))
    var = np.ones((NUM_COLORS, num_features))
    for i, c in enumerate(nb.classes_):
        log_prior[c] = np.log(nb.class_prior_[i])
        mean[c] = nb.theta_[i]
        var[c] = nb.var_[i]
    model = new_model_file("naive_bayes", palette, {"var_smoothing": var_smoothing, "pca": pca is not None})
    model["scaler"] = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
    if pca is not None:
        model["pca"] = {"mean": pca.mean_.tolist(), "components": pca.components_.tolist()}
    model["nb"] = {"log_prior": log_prior.tolist(), "mean": mean.tolist(), "var": var.tolist()}
    return model


if __name__ == "__main__":
    train = np.load(DATA_FOLDER / "train_pixels.npz")
    val = np.load(DATA_FOLDER / "validation_pixels.npz")
    palette = json.load(open(DATA_FOLDER / "palette.json"))["palette_ab"]
    X, y = train["X"], train["y"]
    X_val, y_val = val["X"][:200000], val["y"][:200000]     # 200k validation pixels are plenty

    scaler = StandardScaler().fit(X)
    Xs, Xs_val = scaler.transform(X), scaler.transform(X_val)
    pca = PCA(random_state=0).fit(Xs)          # keeps all 22 directions, only rotates
    Xp, Xp_val = pca.transform(Xs), pca.transform(Xs_val)

    best = None
    for use_pca in [False, True]:
        A, A_val = (Xp, Xp_val) if use_pca else (Xs, Xs_val)
        for var_smoothing in [1e-3, 1e-1, 0.3, 1.0]:
            nb = GaussianNB(var_smoothing=var_smoothing).fit(A, y)
            pred = nb.predict(A_val)
            acc = accuracy_score(y_val, pred)
            f1 = f1_score(y_val, pred, average="macro", zero_division=0)
            print(f"PCA={str(use_pca):5}  var_smoothing={var_smoothing:g}  validation accuracy={acc:.4f}  macro F1={f1:.4f}")
            if best is None or f1 > best[0]:
                best = (f1, use_pca, var_smoothing, nb)

    f1, use_pca, var_smoothing, nb = best
    print("Best: PCA =", use_pca, " var_smoothing =", var_smoothing)
    model = to_model(nb, scaler, pca if use_pca else None, palette, var_smoothing)
    model["soft"]["T"] = calibrate_temperature(model, X_val, y_val)
    print("Soft temperature:", round(model["soft"]["T"], 3))
    save_model(model, "naive_bayes")
