import json
import numpy as np
from sklearn.cluster import MiniBatchKMeans

from config import (DATASET_FOLDER, DATA_FOLDER, NUM_COLORS, PIXELS_PER_IMAGE, TRAIN_PIXELS,
                    VALIDATION_PIXELS_PER_IMAGE, BALANCE_POWER, RANDOM_SEED)
from features import load_work_image, rgb_to_lab, compute_features

rng = np.random.default_rng(RANDOM_SEED)


def sample_pixels(split, pixels_per_image):
    X_parts, ab_parts = [], []
    images = sorted((DATASET_FOLDER / split / "original").glob("*.jpg"))
    print(split, "images:", len(images))
    for number, path in enumerate(images, start=1):
        lab = rgb_to_lab(load_work_image(path))
        X = compute_features(lab[:, :, 0])
        ab = lab[:, :, 1:].reshape(-1, 2)
        chosen = rng.choice(len(X), size=min(pixels_per_image, len(X)), replace=False)
        X_parts.append(X[chosen])
        ab_parts.append(ab[chosen])
        if number % 2000 == 0:
            print(f"  {number}/{len(images)}")
    return np.concatenate(X_parts), np.concatenate(ab_parts)


def nearest_color(ab, palette):
    """Class number of the closest palette colour for every pixel (done in chunks to save memory)."""
    classes = []
    for start in range(0, len(ab), 100000):
        part = ab[start:start + 100000]
        distances = ((part[:, None, :] - palette[None, :, :]) ** 2).sum(axis=2)
        classes.append(distances.argmin(axis=1))
    return np.concatenate(classes)


if __name__ == "__main__":
    DATA_FOLDER.mkdir(parents=True, exist_ok=True)

    X_train, ab_train = sample_pixels("train", PIXELS_PER_IMAGE)
    X_val, ab_val = sample_pixels("validation", VALIDATION_PIXELS_PER_IMAGE)
    print("Training pixels collected:", len(X_train))

    # colour classes
    kmeans = MiniBatchKMeans(n_clusters=NUM_COLORS, random_state=RANDOM_SEED, n_init=3, batch_size=4096)
    kmeans.fit(ab_train)
    centers = kmeans.cluster_centers_
    order = np.argsort(np.hypot(centers[:, 0], centers[:, 1]))     # class 0 = most gray, last = most colourful
    palette = centers[order].astype(np.float32)
    json.dump({"palette_ab": palette.round(3).tolist()}, open(DATA_FOLDER / "palette.json", "w"), indent=1)

    y_train = nearest_color(ab_train, palette)
    y_val = nearest_color(ab_val, palette)

    # balancing: weight = 1 / (class count) ** BALANCE_POWER
    counts = np.bincount(y_train, minlength=NUM_COLORS) + 1
    print("Pixels per colour class before balancing:", counts.tolist())
    weights = (1.0 / counts ** BALANCE_POWER)[y_train]
    weights = weights / weights.sum()
    chosen = rng.choice(len(y_train), size=TRAIN_PIXELS, replace=True, p=weights)
    print("Pixels per colour class after balancing: ", np.bincount(y_train[chosen], minlength=NUM_COLORS).tolist())

    np.savez_compressed(DATA_FOLDER / "train_pixels.npz", X=X_train[chosen], y=y_train[chosen])
    np.savez_compressed(DATA_FOLDER / "validation_pixels.npz", X=X_val, y=y_val)
    print("Saved palette.json, train_pixels.npz, validation_pixels.npz in", DATA_FOLDER)
