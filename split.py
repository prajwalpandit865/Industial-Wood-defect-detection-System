import os
import shutil
from glob import glob
from sklearn.model_selection import train_test_split

BASE = r"C:\Users\Prajwal Pandit\Documents\AUTOMATED  INDUSTRIAL  DEFECT  DETECTION  USING  MACHINE LEARNING\wood_dataset\balanced_dataset"

images = sorted(glob(os.path.join(BASE, "images", "*.*")))
labels = sorted(glob(os.path.join(BASE, "labels", "*.txt")))

# Map images to labels
pairs = []
for img in images:
    name = os.path.basename(img).split('.')[0]
    lbl = os.path.join(BASE, "labels", name + ".txt")
    if os.path.exists(lbl):
        pairs.append((img, lbl))

# Split
train, temp = train_test_split(pairs, test_size=0.3, random_state=42)
val, test = train_test_split(temp, test_size=0.33, random_state=42)

splits = {"train": train, "val": val, "test": test}

OUT = os.path.join(BASE, "split")
os.makedirs(OUT, exist_ok=True)

for s, data in splits.items():
    img_out = os.path.join(OUT, s, "images")
    lbl_out = os.path.join(OUT, s, "labels")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    for img, lbl in data:
        shutil.copy(img, img_out)
        shutil.copy(lbl, lbl_out)

print("DONE — dataset split successfully!")
