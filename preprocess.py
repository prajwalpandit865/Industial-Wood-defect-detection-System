import os
import shutil
import random

DATASET_PATH = r"C:\Users\Prajwal Pandit\Documents\AUTOMATED  INDUSTRIAL  DEFECT  DETECTION  USING  MACHINE LEARNING\wood_dataset"
IMG_DIR = os.path.join(DATASET_PATH, "Images - 1")
LBL_DIR = os.path.join(DATASET_PATH, "Bounding Boxes - YOLO Format - 1")

OUTPUT_DIR = os.path.join(DATASET_PATH, "balanced_dataset")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "images"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "labels"), exist_ok=True)

TARGET = 500  # desired samples per class

# ------------- STEP 1: Load valid image-label pairs -------------
pairs = []

for lbl_file in os.listdir(LBL_DIR):
    if not lbl_file.endswith(".txt"):
        continue
    
    img_name = lbl_file.replace(".txt", ".jpg")
    img_path = os.path.join(IMG_DIR, img_name)
    lbl_path = os.path.join(LBL_DIR, lbl_file)

    if not os.path.exists(img_path):
        continue

    # Check if label file has at least one line
    with open(lbl_path, "r") as f:
        lines = f.readlines()
        if len(lines) == 0:
            continue  # skip empty labels

    pairs.append((img_path, lbl_path))

print(f"Valid pairs found: {len(pairs)}")

# ------------- STEP 2: Group samples by class -------------
class_groups = {}

for img_path, lbl_path in pairs:
    with open(lbl_path, "r") as f:
        first_line = f.readline().strip()
        cls = int(first_line.split()[0])  # class is first token

    if cls not in class_groups:
        class_groups[cls] = []

    class_groups[cls].append((img_path, lbl_path))

# Display class count
print("\n=== CURRENT CLASS DISTRIBUTION ===")
for cls, samples in class_groups.items():
    print(f"Class {cls}: {len(samples)} images")

# ------------- STEP 3: Undersample / Oversample to 500 -------------
print("\n=== BALANCING TO 500 EACH CLASS ===")

for cls, samples in class_groups.items():
    print(f"\nProcessing Class {cls} ...")

    if len(samples) > TARGET:
        # Undersample
        final_samples = random.sample(samples, TARGET)
        print(f"Reduced {len(samples)} → {TARGET}")

    elif len(samples) < TARGET:
        # Oversample (duplicate)
        extra_needed = TARGET - len(samples)
        final_samples = samples.copy()
        duplicates = random.choices(samples, k=extra_needed)
        final_samples.extend(duplicates)
        print(f"Added {extra_needed} duplicates ({len(samples)} → {TARGET})")

    else:
        final_samples = samples
        print(f"Already exactly {TARGET}")

    # Save files into new balanced folder
    for i, (img_path, lbl_path) in enumerate(final_samples):
        base = f"class{cls}_{i}"

        new_img_path = os.path.join(OUTPUT_DIR, "images", base + ".jpg")
        new_lbl_path = os.path.join(OUTPUT_DIR, "labels", base + ".txt")

        shutil.copy(img_path, new_img_path)
        shutil.copy(lbl_path, new_lbl_path)

print("\n=== DONE! Balanced dataset saved to: ===")
print(OUTPUT_DIR)
