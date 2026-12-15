from pathlib import Path

SOURCE_FOLDER = Path(r"D:\MLprojectFINAL\datasubset")

CODE_FOLDER = Path(__file__).resolve().parent
WORK_FOLDER = CODE_FOLDER / "chromavision"

DATASET_FOLDER = WORK_FOLDER / "dataset"      
DATA_FOLDER = WORK_FOLDER / "data"            
MODEL_FOLDER = WORK_FOLDER / "models"         
RESULTS_FOLDER = WORK_FOLDER / "results"      

SPLITS = ["train", "validation", "test"]
TRAIN_PART = 0.70          
VALIDATION_PART = 0.15
RANDOM_SEED = 42

# ---- dataset cleaning ----
MIN_SIDE = 64              # images smaller than this (in pixels) are thrown out
MIN_COLORFULNESS = 5.0     # average Lab chroma below this = already a black and white photo
NEAR_DUPLICATE_BITS = 4    # two images whose 64-bit picture hash differs in <= 4 bits = same photo
SAVED_IMAGE_SIDE = 256     # copies are resized so the LONG side is 256 px (keeps shape, saves disk)

# ---- features / training ----
WORK_SIZE = 128            # models work on images whose long side is 128 px
NUM_COLORS = 32            # number of colour classes (k-means clusters of the a,b colour values)
PIXELS_PER_IMAGE = 100     # random pixels taken from each training image
TRAIN_PIXELS = 300000      # pixels used to train ID3 and Naive Bayes
SVM_PIXELS = 120000        # SVM is the slowest, so it gets fewer pixels (about 15-30 min)
SVM_RANDOM_FEATURES = 1024 # more = closer to a real RBF SVM, but slower and a bigger model file
VALIDATION_PIXELS_PER_IMAGE = 200
BALANCE_POWER = 0.5        # 0 = keep natural colour frequencies, 1 = every colour equally often
SMOOTH_SIZE = 5            # the predicted colour map is blurred with a 5x5 box so it looks less noisy
ANNEAL = 0.4               # < 1 makes the blended colours more vivid (Zhang et al. 2016 used 0.38)


# running "python config.py" shows where everything is read from / written to
if __name__ == "__main__":
    print("Reading images from:", SOURCE_FOLDER, "| exists:", SOURCE_FOLDER.exists())
    if SOURCE_FOLDER.exists():
        print("  images there:", sum(1 for p in SOURCE_FOLDER.iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png"]))
    print("Writing everything to:", WORK_FOLDER)
    for folder in [DATASET_FOLDER, DATA_FOLDER, MODEL_FOLDER, RESULTS_FOLDER]:
        print("  ", folder, "| exists:", folder.exists())
