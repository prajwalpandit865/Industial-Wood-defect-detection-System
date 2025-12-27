import os
import shutil
from pathlib import Path

# BASE DATASET FOLDER
BASE = r"C:\Users\Prajwal Pandit\Documents\AUTOMATED  INDUSTRIAL  DEFECT  DETECTION  USING  MACHINE LEARNING\archive (2)"

# Paths
images_dir = Path(BASE) / "images"
labels_source = Path(BASE) / "Bounding Boxes - YOLO Format - 1"

# Output labels folder
labels_dir = Path(BASE) / "labels"
(labels_dir / "train").mkdir(parents=True, exist_ok=True)
(labels_dir / "val").mkdir(parents=True, exist_ok=True)
(labels_dir / "test").mkdir(parents=True, exist_ok=True)

def copy_matching_labels(image_split_folder, output_label_folder):
    count = 0
    for img_file in image_split_folder.glob("*.*"):
        stem = img_file.stem
        label_file = labels_source / f"{stem}.txt"

        if label_file.exists():
            shutil.copy(label_file, output_label_folder / f"{stem}.txt")
            count += 1

    return count

# Copy labels based on images
train_count = copy_matching_labels(images_dir / "train", labels_dir / "train")
val_count   = copy_matching_labels(images_dir / "val", labels_dir / "val")
test_count  = copy_matching_labels(images_dir / "test", labels_dir / "test")

print("\nLabel split complete!")
print(f"Train labels: {train_count}")
print(f"Val labels  : {val_count}")
print(f"Test labels : {test_count}")
