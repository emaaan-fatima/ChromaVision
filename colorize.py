import json
import warnings
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage import color

# lab2rgb warns when a colour is outside what a screen can show; it clips it, which is fine
warnings.filterwarnings("ignore", message=".*negative Z values.*")

from config import MODEL_FOLDER, WORK_SIZE
from features import compute_features


def load_model(name_or_path):
    path = MODEL_FOLDER / f"{name_or_path}.json" if "." not in str(name_or_path) else name_or_path
    if not Path(path).exists():
        print("Model file not found:", path)
        print("Files in", MODEL_FOLDER, ":", [p.name for p in MODEL_FOLDER.glob("*")] if MODEL_FOLDER.exists() else "folder does not exist")
        print("Run id3.py, naive_bayes.py and svm.py first (they save the models there).")
        sys.exit(1)
    with open(path) as f:
        model = json.load(f)
    if model["model"] == "id3":
        prepare_tree(model)
    return model


def prepare_tree(model):
    """Put the ID3 tree into numpy tables so we can send all pixels down the tree at once."""
    nodes = model["tree"]
    n = len(nodes)
    max_kids = max(len(node[2]) for node in nodes if len(node) == 3)
    model["_feature"] = np.full(n, -1)
    model["_kids"] = np.zeros((n, max_kids), dtype=int)
    model["_edges"] = np.full((n, max_kids - 1), np.inf)
    model["_probs"] = np.zeros((n, len(model["palette"])))
    for i, node in enumerate(nodes):
        if len(node) == 3:                       # internal node: [feature, edges, children]
            feature, edges, kids = node
            model["_feature"][i] = feature
            model["_kids"][i, :len(kids)] = kids
            model["_edges"][i, :len(edges)] = edges
        else:                                    # leaf: [class, class probabilities]
            model["_probs"][i] = node[1]


def model_scores(model, X):
    """One score per colour class for every pixel. Higher = more likely."""
    if model["model"] == "id3":
        node = np.zeros(len(X), dtype=int)               # every pixel starts at the root
        active = model["_feature"][node] >= 0
        while active.any():
            idx = np.where(active)[0]
            here = node[idx]
            values = X[idx, model["_feature"][here]]
            branch = (model["_edges"][here] < values[:, None]).sum(axis=1)   # which bin the value falls in
            node[idx] = model["_kids"][here, branch]
            active[idx] = model["_feature"][node[idx]] >= 0
        return np.log(model["_probs"][node] + 1e-3)

    Xs = (X - np.array(model["scaler"]["mean"])) / np.array(model["scaler"]["scale"])

    if model["model"] == "naive_bayes":
        if "pca" in model:     # optional: rotate features so they are uncorrelated (helps the "naive" assumption)
            Xs = (Xs - np.array(model["pca"]["mean"])) @ np.array(model["pca"]["components"]).T
        nb = model["nb"]
        mean, var = np.array(nb["mean"]), np.array(nb["var"])
        scores = np.zeros((len(X), len(mean)))
        for c in range(len(mean)):    # log P(class) + sum of log Gaussian P(feature | class)
            scores[:, c] = nb["log_prior"][c] - 0.5 * np.sum(
                np.log(2 * np.pi * var[c]) + (Xs - mean[c]) ** 2 / var[c], axis=1)
        return scores

    if model["model"] == "svm":
        svm = model["svm"]
        Z = Xs
        if "rff" in svm:     # random Fourier features = approximation of the RBF kernel
            W, b = np.array(svm["rff"]["W"]), np.array(svm["rff"]["b"])
            Z = np.sqrt(2.0 / W.shape[1]) * np.cos(Xs @ W + b)
        return Z @ np.array(svm["coef"]).T + np.array(svm["intercept"])

    raise ValueError("unknown model type " + model["model"])


def softmax(scores, temperature=1.0):
    s = scores / temperature
    s = s - s.max(axis=1, keepdims=True)
    p = np.exp(s)
    return p / p.sum(axis=1, keepdims=True)


def blend_colors(probs, palette, anneal):
    """Annealed mean: sharpen the probabilities (anneal < 1) then average the palette colours."""
    p = np.power(np.maximum(probs, 1e-12), 1.0 / anneal)
    p = p / p.sum(axis=1, keepdims=True)
    return p @ palette


def calibrate_temperature(model, X_val, y_val):
    """Pick the temperature that makes the probabilities most honest on validation pixels
    (lowest average -log P(true class)). Naive Bayes is far too confident, so its T is large."""
    scores = model_scores(model, X_val)
    best_T, best_loss = 1.0, np.inf
    for T in np.exp(np.linspace(np.log(0.02), np.log(50), 40)):
        p = softmax(scores, T)
        loss = -np.mean(np.log(p[np.arange(len(y_val)), y_val] + 1e-12))
        if loss < best_loss:
            best_T, best_loss = float(T), loss
    return best_T


def predict_ab(model, L, mode="soft"):
    """L: lightness at work size. Returns (h, w, 2) colour map (smoothed) and the hard classes."""
    h, w = L.shape
    scores = model_scores(model, compute_features(L))
    palette = np.array(model["palette"])
    classes = scores.argmax(axis=1)
    if mode == "hard":
        ab = palette[classes]
    else:
        ab = blend_colors(softmax(scores, model["soft"]["T"]), palette, model["soft"]["A"])
    ab = ab.reshape(h, w, 2)
    k = model["meta"].get("smooth_ab_box", 0)
    if k:
        for c in range(2):
            ab[:, :, c] = ndimage.uniform_filter(ab[:, :, c], size=k, mode="nearest")
    return ab, classes


def colorize_image(model, path, mode="soft"):
    """Full size colour result (uint8 RGB) for any image file (gray or colour)."""
    image = Image.open(path).convert("RGB")
    full = np.array(image, dtype=np.float32) / 255.0
    w, h = image.size
    scale = WORK_SIZE / max(w, h)
    small = np.array(image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR),
                     dtype=np.float32) / 255.0
    ab_small, _ = predict_ab(model, color.rgb2lab(small)[:, :, 0], mode)

    # enlarge the colour map to full size and put it together with the full size lightness
    ab_full = np.zeros((h, w, 2))
    for c in range(2):
        ab_full[:, :, c] = np.array(Image.fromarray(ab_small[:, :, c].astype(np.float32)).resize((w, h), Image.BILINEAR))
    L_full = color.rgb2lab(full)[:, :, 0]
    rgb = color.lab2rgb(np.dstack([L_full, ab_full]))
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


if __name__ == "__main__":
    from config import DATASET_FOLDER, RESULTS_FOLDER

    if len(sys.argv) > 1:
        # python colorize.py photo.jpg [id3|naive_bayes|svm] [soft|hard]
        image_path = sys.argv[1]
        model_name = sys.argv[2] if len(sys.argv) > 2 else "svm"
        mode = sys.argv[3] if len(sys.argv) > 3 else "soft"
        result = Image.fromarray(colorize_image(load_model(model_name), image_path, mode))
        out = image_path.rsplit(".", 1)[0] + f"_{model_name}_{mode}.png"
        result.save(out)
        print("Saved", out)
        result.show()                                   # opens it in your image viewer
    else:
        # no arguments (e.g. you pressed Run in VS Code): colour 5 test grayscale images with all 3 models
        out_folder = RESULTS_FOLDER / "colorize_demo"
        out_folder.mkdir(parents=True, exist_ok=True)
        models = {name: load_model(name) for name in ["id3", "naive_bayes", "svm"]}
        gray_images = sorted((DATASET_FOLDER / "test" / "grayscale").glob("*.jpg"))[:5]
        if not gray_images:
            print("No test images found in", DATASET_FOLDER / "test" / "grayscale", "- run steps 1 to 5 first")
            sys.exit()
        for path in gray_images:
            panels = [np.array(Image.open(path).convert("RGB"))]
            for name, model in models.items():
                panels.append(colorize_image(model, path, "soft"))
            panels.append(np.array(Image.open(DATASET_FOLDER / "test" / "original" / path.name).convert("RGB")))
            sheet = Image.fromarray(np.concatenate(panels, axis=1))
            sheet.save(out_folder / path.name.replace(".jpg", ".png"))
            print("Saved", out_folder / path.name.replace(".jpg", ".png"))
        print("Picture order: gray | ID3 | Naive Bayes | SVM | original")
        sheet.show()                                    # shows the last one

def new_model_file(model_type, palette, meta=None):
    """The common part of every saved model (format "chromavision/v2", read by the web app)."""
    from features import FEATURE_SPEC, FEATURE_NAMES
    from config import SMOOTH_SIZE, ANNEAL
    return {"format": "chromavision/v2", "model": model_type, "work_size": WORK_SIZE,
            "feature_spec": FEATURE_SPEC, "features": FEATURE_NAMES,
            "palette": np.round(np.array(palette, dtype=float), 3).tolist(),
            "soft": {"T": 1.0, "A": ANNEAL},
            "meta": {"smooth_ab_box": SMOOTH_SIZE, **(meta or {})}}


def save_model(model, name):
    MODEL_FOLDER.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in model.items() if not k.startswith("_")}   # drop the helper tables
    with open(MODEL_FOLDER / f"{name}.json", "w") as f:
        json.dump(clean, f, separators=(",", ":"))
    print("Saved", MODEL_FOLDER / f"{name}.json")
