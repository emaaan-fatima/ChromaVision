import hashlib
import numpy as np
import pandas as pd
from PIL import Image
from skimage import color

from config import SOURCE_FOLDER, DATA_FOLDER, MIN_SIDE, MIN_COLORFULNESS


def difference_hash(image):
    
    small = np.array(image.convert("L").resize((9, 8), Image.BILINEAR), dtype=int)
    bits = small[:, 1:] > small[:, :-1]
    value = 0
    for bit in bits.flatten():
        value = value * 2 + int(bit)
    return value


def colorfulness(image):
    
    small = image.copy()
    small.thumbnail((64, 64))
    lab = color.rgb2lab(np.array(small) / 255.0)
    return float(np.mean(np.hypot(lab[:, :, 1], lab[:, :, 2])))


if __name__ == "__main__":
    DATA_FOLDER.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in SOURCE_FOLDER.iterdir()
                if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png"])
    print("Images found:", len(files))

    rows = []
    for number, path in enumerate(files, start=1):
        row = {"file": path.name, "status": "ok", "reason": "",
            "width": 0, "height": 0, "colorfulness": 0.0, "md5": "", "dhash": ""}
        try:
            image = Image.open(path).convert("RGB")
            row["width"], row["height"] = image.size
            row["md5"] = hashlib.md5(image.tobytes()).hexdigest()
            row["dhash"] = format(difference_hash(image), "016x")   
            row["colorfulness"] = round(colorfulness(image), 2)

            if min(image.size) < MIN_SIDE:
                row["status"], row["reason"] = "bad", "too small"
            elif row["colorfulness"] < MIN_COLORFULNESS:
                row["status"], row["reason"] = "bad", "black and white"
        except Exception as error:
            row["status"], row["reason"] = "bad", "cannot open: " + type(error).__name__

        rows.append(row)
        if number % 1000 == 0:
            print(f"checked {number}/{len(files)}")

    info = pd.DataFrame(rows)
    info.to_csv(DATA_FOLDER / "image_info.csv", index=False)

    print("\nSaved", DATA_FOLDER / "image_info.csv")
    print(info["status"].value_counts())
    print(info.loc[info["status"] == "bad", "reason"].value_counts())
