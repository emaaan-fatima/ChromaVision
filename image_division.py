import random
import pandas as pd
from PIL import Image

from config import (SOURCE_FOLDER, DATASET_FOLDER, DATA_FOLDER, SPLITS,
                    TRAIN_PART, VALIDATION_PART, RANDOM_SEED, SAVED_IMAGE_SIDE)

if __name__ == "__main__":
    clean = pd.read_csv(DATA_FOLDER / "clean_images.csv")
    files = clean["file"].tolist()

    random.seed(RANDOM_SEED)
    random.shuffle(files)

    total = len(files)
    train_count = int(total * TRAIN_PART)
    validation_count = int(total * VALIDATION_PART)
    split_of = {}
    for i, name in enumerate(files):
        if i < train_count:
            split_of[name] = "train"
        elif i < train_count + validation_count:
            split_of[name] = "validation"
        else:
            split_of[name] = "test"

    for split in SPLITS:
        (DATASET_FOLDER / split / "original").mkdir(parents=True, exist_ok=True)

    for number, name in enumerate(files, start=1):
        out_path = DATASET_FOLDER / split_of[name] / "original" / (name.rsplit(".", 1)[0] + ".jpg")
        if not out_path.exists():                      # lets you re-run after a crash
            image = Image.open(SOURCE_FOLDER / name).convert("RGB")
            image.thumbnail((SAVED_IMAGE_SIDE, SAVED_IMAGE_SIDE), Image.LANCZOS)
            image.save(out_path, quality=95)
        if number % 2000 == 0:
            print(f"copied {number}/{total}")

    table = pd.DataFrame({"file": list(split_of), "split": list(split_of.values())})
    table.to_csv(DATA_FOLDER / "split.csv", index=False)
    print(table["split"].value_counts())
    print("Image division done!")
