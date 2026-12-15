from config import DATASET_FOLDER, SPLITS

if __name__ == "__main__":
    all_ok = True
    seen = {}
    for split in SPLITS:
        original_names = {p.name for p in (DATASET_FOLDER / split / "original").glob("*.jpg")}
        grayscale_names = {p.name for p in (DATASET_FOLDER / split / "grayscale").glob("*.jpg")}

        print()
        print(split.upper())
        print("Original images:", len(original_names))
        print("Grayscale images:", len(grayscale_names))
        print("Matching pairs:", len(original_names & grayscale_names))
        print("Missing grayscale:", len(original_names - grayscale_names))
        print("Missing original:", len(grayscale_names - original_names))
        if original_names != grayscale_names:
            all_ok = False

        for name in original_names:
            if name in seen:
                print("  LEAK:", name, "is in", seen[name], "and", split)
                all_ok = False
            seen[name] = split

    print("\nDataset OK!" if all_ok else "\nSomething is wrong, see above.")
