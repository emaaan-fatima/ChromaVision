
import json
import warnings
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score

from config import DATASET_FOLDER, DATA_FOLDER, RESULTS_FOLDER, NUM_COLORS
from features import load_work_image, rgb_to_lab
from colorize import load_model, predict_ab
from build_dataset import nearest_color
from skimage import color

warnings.filterwarnings("ignore", message=".*negative Z values.*")

MAX_TEST_IMAGES = 500
SAVE_FIRST = 20
MODELS = ["id3", "naive_bayes", "svm"]


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 10 * np.log10(1.0 / mse)


def lab_to_rgb(L, ab):
    return np.clip(color.lab2rgb(np.dstack([L, ab])), 0, 1)


if __name__ == "__main__":
    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    models = {name: load_model(name) for name in MODELS}
    palette = np.array(json.load(open(DATA_FOLDER / "palette.json"))["palette_ab"])
    majority = int(np.bincount(np.load(DATA_FOLDER / "train_pixels.npz")["y"], minlength=NUM_COLORS).argmax())

    images = sorted((DATASET_FOLDER / "test" / "original").glob("*.jpg"))[:MAX_TEST_IMAGES]
    print("Test images:", len(images))

    scores = {(name, mode): {"acc": [], "close": [], "ab_error": [], "psnr": [], "colorfulness": []}
              for name in MODELS for mode in ["hard", "soft"]}
    gray_psnr, gray_error, gray_close, majority_acc, majority_close, true_colorfulness = [], [], [], [], [], []
    all_true, all_pred = [], {name: [] for name in MODELS}

    for number, path in enumerate(images):
        rgb = load_work_image(path)
        lab = rgb_to_lab(rgb)
        L, ab_true = lab[:, :, 0], lab[:, :, 1:]
        true_classes = nearest_color(ab_true.reshape(-1, 2), palette)

        gray = lab_to_rgb(L, np.zeros_like(ab_true))
        gray_psnr.append(psnr(gray, rgb))
        gray_error.append(np.abs(ab_true).mean())
        gray_close.append(np.mean(np.hypot(ab_true[:, :, 0], ab_true[:, :, 1]) < 15))
        majority_acc.append(np.mean(true_classes == majority))
        flat_true = ab_true.reshape(-1, 2)
        majority_close.append(np.mean(np.hypot(*(palette[majority] - flat_true).T) < 15))
        true_colorfulness.append(np.hypot(ab_true[:, :, 0], ab_true[:, :, 1]).mean())
        all_true.append(true_classes[::5])          # every 5th pixel is enough for macro F1

        panels = [gray]
        for name in MODELS:
            for mode in ["hard", "soft"]:
                ab, classes = predict_ab(models[name], L, mode)
                out = lab_to_rgb(L, ab)
                s = scores[(name, mode)]
                s["acc"].append(np.mean(classes == true_classes))
                s["close"].append(np.mean(np.hypot(*(ab.reshape(-1, 2) - flat_true).T) < 15))
                s["ab_error"].append(np.abs(ab - ab_true).mean())
                s["psnr"].append(psnr(out, rgb))
                s["colorfulness"].append(np.hypot(ab[:, :, 0], ab[:, :, 1]).mean())
                if mode == "soft":
                    panels.append(out)
                else:
                    all_pred[name].append(classes[::5])
        panels.append(rgb)

        if number < SAVE_FIRST:
            sheet = np.concatenate(panels, axis=1)
            Image.fromarray((sheet * 255).astype(np.uint8)).save(RESULTS_FOLDER / f"compare_{number:02d}.png")
        if (number + 1) % 50 == 0:
            print(f"{number+1}/{len(images)}")

    y_true = np.concatenate(all_true)
    rows = []
    for (name, mode), s in scores.items():
        rows.append({"model": name, "mode": mode,
                     "pixel accuracy %": 100 * np.mean(s["acc"]),
                     "close colour %": 100 * np.mean(s["close"]),
                     "macro F1": f1_score(y_true, np.concatenate(all_pred[name]), average="macro",
                                          labels=list(range(NUM_COLORS)), zero_division=0),
                     "colour error (ab MAE)": np.mean(s["ab_error"]),
                     "PSNR dB": np.mean(s["psnr"]),
                     "colorfulness": np.mean(s["colorfulness"])})
    rows.append({"model": "baseline: leave gray", "mode": "-", "colour error (ab MAE)": np.mean(gray_error),
                 "close colour %": 100 * np.mean(gray_close),
                 "PSNR dB": np.mean(gray_psnr), "colorfulness": 0.0})
    rows.append({"model": "baseline: most common class", "mode": "-",
                 "pixel accuracy %": 100 * np.mean(majority_acc), "close colour %": 100 * np.mean(majority_close),
                 "macro F1": f1_score(y_true, np.full_like(y_true, majority), average="macro",
                                      labels=list(range(NUM_COLORS)), zero_division=0)})
    rows.append({"model": "real photos", "mode": "-", "colorfulness": np.mean(true_colorfulness)})

    table = pd.DataFrame(rows).round(3)
    pd.set_option("display.width", 200)
    print()
    print(table.to_string(index=False))
    table.to_csv(RESULTS_FOLDER / "comparison.csv", index=False)
    print("\nSaved comparison.csv and compare_XX.png in", RESULTS_FOLDER)
    print("Picture order: gray | ID3 | Naive Bayes | SVM | original")
