import numpy as np
from PIL import Image
from skimage import color

from config import DATASET_FOLDER, SPLITS


def to_gray_same_lightness(rgb_image):
    lab = color.rgb2lab(np.array(rgb_image) / 255.0)
    lab[:, :, 1] = 0       # remove colour (a channel)
    lab[:, :, 2] = 0       # remove colour (b channel)
    gray_rgb = color.lab2rgb(lab)
    gray = np.clip(np.round(gray_rgb[:, :, 0] * 255), 0, 255).astype(np.uint8)
    return Image.fromarray(gray, "L")


if __name__ == "__main__":
    for split in SPLITS:
        original_folder = DATASET_FOLDER / split / "original"
        grayscale_folder = DATASET_FOLDER / split / "grayscale"
        grayscale_folder.mkdir(parents=True, exist_ok=True)

        images = sorted(original_folder.glob("*.jpg"))
        print(split, "images found:", len(images))
        for number, path in enumerate(images, start=1):
            out_path = grayscale_folder / path.name
            if not out_path.exists():
                to_gray_same_lightness(Image.open(path).convert("RGB")).save(out_path, quality=95)
            if number % 2000 == 0:
                print(f"  converted {number}/{len(images)}")
    print("\nDone!")
