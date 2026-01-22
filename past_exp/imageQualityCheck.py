from pathlib import Path
from PIL import Image
import imagehash
from collections import defaultdict

# ============================
# Checking for duplicated images (code adapted from CGPT)
# Can be deleted later or keep?
# ============================

VALID_EXT = {".jpg", ".jpeg", ".png"}

def find_similar(folder):
    hashes = {}
    duplicates = []
    class_counts = defaultdict(int)

    for img_path in Path(folder).rglob("*.*"):
        if img_path.suffix.lower() not in VALID_EXT:
            continue

        class_name = img_path.parent.name
        class_counts[class_name] += 1

        try:
            h = imagehash.phash(Image.open(img_path))
        except:
            continue

        if h in hashes:
            duplicates.append((str(img_path), str(hashes[h])))
        else:
            hashes[h] = img_path

    return duplicates, class_counts

dataset_dir = "/Users/angelineyap/Desktop/ML_images/train"

dups, counts = find_similar(dataset_dir)

print("\n=== IMAGE COUNT PER TRAINING CLASS ===")
for cls, cnt in counts.items():
    print(f"{cls}: {cnt} images")

print("\n=== VISUALLY SIMILAR DUPLICATES ===")
if len(dups) == 0:
    print("None. Congrats, you've cleaned up well!")
else:
    for dup, orig in dups:
        print(f"{dup}\n≈ {orig}\n")