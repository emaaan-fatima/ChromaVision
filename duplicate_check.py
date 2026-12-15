import numpy as np
import pandas as pd

from config import DATA_FOLDER, NEAR_DUPLICATE_BITS


def count_different_bits(one_hash, many_hashes):
    
    different = np.bitwise_xor(many_hashes, one_hash)
    if hasattr(np, "bitwise_count"):          
        return np.bitwise_count(different).astype(int)
    count = np.zeros(len(many_hashes), dtype=int)
    for bit in range(64):
        count += ((different >> np.uint64(bit)) & np.uint64(1)).astype(int)
    return count


if __name__ == "__main__":
    info = pd.read_csv(DATA_FOLDER / "image_info.csv", dtype={"dhash": str, "md5": str})
    good = info[info["status"] == "ok"].sort_values("file").reset_index(drop=True)
    print("Good images from step 1:", len(good))

    duplicates = []

    first_with_md5 = {}
    keep = []
    for _, row in good.iterrows():
        if row["md5"] in first_with_md5:
            duplicates.append({"removed": row["file"], "kept": first_with_md5[row["md5"]],
                            "type": "exact", "different_bits": 0})
        else:
            first_with_md5[row["md5"]] = row["file"]
            keep.append(row)
    good = pd.DataFrame(keep).reset_index(drop=True)
    print("Exact duplicates:", len(duplicates))

    
    hashes = np.array([int(h, 16) for h in good["dhash"]], dtype=np.uint64)
    kept_index = []                      
    for i in range(len(good)):
        if kept_index:
            bits = count_different_bits(hashes[i], hashes[kept_index])
            closest = int(np.argmin(bits))
            if bits[closest] <= NEAR_DUPLICATE_BITS:
                duplicates.append({"removed": good.loc[i, "file"],
                                "kept": good.loc[kept_index[closest], "file"],
                                "type": "near", "different_bits": int(bits[closest])})
                continue
        kept_index.append(i)
        if (i + 1) % 5000 == 0:
            print(f"compared {i+1}/{len(good)}")

    clean = good.loc[kept_index, ["file", "width", "height"]]
    pd.DataFrame(duplicates, columns=["removed", "kept", "type", "different_bits"]).to_csv(
        DATA_FOLDER / "duplicates.csv", index=False)
    clean.to_csv(DATA_FOLDER / "clean_images.csv", index=False)

    print("Near duplicates:", sum(d["type"] == "near" for d in duplicates))
    print("Clean images left:", len(clean))
    print("Saved duplicates.csv and clean_images.csv in", DATA_FOLDER)
