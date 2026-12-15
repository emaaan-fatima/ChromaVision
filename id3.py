import json
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from config import DATA_FOLDER, NUM_COLORS
from colorize import new_model_file, save_model, prepare_tree, model_scores, calibrate_temperature

NUM_BINS = 8               # changed by the tuning loop below


def fit_bins(X):
    """Quantile edges per feature: 7 edges -> 8 bins with about the same number of pixels."""
    qs = np.linspace(0, 1, NUM_BINS + 1)[1:-1]
    return [np.quantile(X[:, f], qs).tolist() for f in range(X.shape[1])]


def apply_bins(X, edges):
    """Bin number = how many edges are smaller than the value (same rule as the web app)."""
    B = np.zeros(X.shape, dtype=np.int64)
    for f in range(X.shape[1]):
        B[:, f] = np.searchsorted(np.array(edges[f]), X[:, f], side="left")
    return B


def entropy(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log2(p)).sum())


def information_gain(bins_column, y, parent_entropy):
    # table[b, c] = number of pixels in bin b with colour class c
    table = np.bincount(bins_column * NUM_COLORS + y, minlength=NUM_BINS * NUM_COLORS).reshape(NUM_BINS, NUM_COLORS)
    weighted = 0.0
    for b in range(NUM_BINS):
        weighted += table[b].sum() / len(y) * entropy(table[b])
    return parent_entropy - weighted


def class_probabilities(y):
    counts = np.bincount(y, minlength=NUM_COLORS)
    return (counts + 0.1) / (counts.sum() + 0.1 * NUM_COLORS)     # small smoothing so nothing is exactly 0


def build_tree(B, y, features, max_depth, min_samples, depth=0):
    probs = class_probabilities(y)
    leaf = {"leaf": int(probs.argmax()), "probs": probs}

    if len(np.unique(y)) == 1 or depth >= max_depth or len(y) < min_samples or not features:
        return leaf

    parent_entropy = entropy(np.bincount(y, minlength=NUM_COLORS))
    best_feature, best_gain = None, 1e-3
    for f in features:
        gain = information_gain(B[:, f], y, parent_entropy)
        if gain > best_gain:
            best_feature, best_gain = f, gain
    if best_feature is None:
        return leaf

    remaining = [f for f in features if f != best_feature]
    children = []
    for b in range(NUM_BINS):
        rows = B[:, best_feature] == b
        if rows.sum() == 0:
            children.append(leaf)          # no training pixel went here: use the parent's answer
        else:
            children.append(build_tree(B[rows], y[rows], remaining, max_depth, min_samples, depth + 1))
    return {"feature": best_feature, "children": children}


def tree_to_model(tree, edges, palette, depth, min_samples):
    """Flatten the nested dict tree into the list format the web app reads:
       leaf = [class, probabilities], internal node = [feature, edges, [child positions]]"""
    nodes = []

    def add(node):
        position = len(nodes)
        nodes.append(None)
        if "leaf" in node:
            nodes[position] = [node["leaf"], np.round(node["probs"], 4).tolist()]
        else:
            kids = [add(child) for child in node["children"]]
            nodes[position] = [int(node["feature"]), edges[node["feature"]], kids]
        return position

    add(tree)
    model = new_model_file("id3", palette, {"depth": depth, "min_samples": min_samples, "bins": NUM_BINS})
    model["tree"] = nodes
    prepare_tree(model)
    return model


def count_leaves(tree):
    return 1 if "leaf" in tree else sum(count_leaves(c) for c in tree["children"])


if __name__ == "__main__":
    train = np.load(DATA_FOLDER / "train_pixels.npz")
    val = np.load(DATA_FOLDER / "validation_pixels.npz")
    palette = json.load(open(DATA_FOLDER / "palette.json"))["palette_ab"]
    X, y = train["X"], train["y"]
    X_val, y_val = val["X"][:200000], val["y"][:200000]     # 200k validation pixels are plenty (and faster)
    print("Training pixels:", X.shape, " validation pixels:", X_val.shape)

    all_features = list(range(X.shape[1]))

    # tuning on validation:
    #   NUM_BINS   : 8-way splits use up the pixels after ~4 levels, so max depth never mattered.
    #                With 4 bins each split is gentler and the tree can actually grow deeper.
    #   max_depth / min_samples: how big the tree may grow
    best = None
    for NUM_BINS in [4, 8]:
        edges = fit_bins(X)
        B = apply_bins(X, edges)
        for depth in [8, 14]:
            for min_samples in [200, 500, 1000]:
                tree = build_tree(B, y, all_features, depth, min_samples)
                model = tree_to_model(tree, edges, palette, depth, min_samples)
                pred = model_scores(model, X_val).argmax(axis=1)
                acc = accuracy_score(y_val, pred)
                f1 = f1_score(y_val, pred, average="macro", zero_division=0)
                print(f"bins={NUM_BINS} max_depth={depth:2d} min_samples={min_samples:4d}  leaves={count_leaves(tree):6d}  "
                      f"validation accuracy={acc:.4f}  macro F1={f1:.4f}")
                if best is None or f1 > best[0]:
                    best = (f1, depth, min_samples, model)

    f1, depth, min_samples, model = best
    print("Best: bins =", model["meta"]["bins"], " max_depth =", depth, " min_samples =", min_samples)
    model["soft"]["T"] = calibrate_temperature(model, X_val, y_val)
    print("Soft temperature:", round(model["soft"]["T"], 3))
    save_model(model, "id3")
