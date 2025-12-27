import os

DATASET_PATH = r"C:\Users\Prajwal Pandit\Documents\AUTOMATED  INDUSTRIAL  DEFECT  DETECTION  USING  MACHINE LEARNING\wood_dataset"

IMG_DIR = os.path.join(DATASET_PATH, "Images - 1")
LBL_DIR = os.path.join(DATASET_PATH, "Bounding Boxes - YOLO Format - 1")

# valid image extensions
img_ext = [".jpg", ".jpeg", ".png"]

# count images
images = [
    f for f in os.listdir(IMG_DIR)
    if os.path.splitext(f)[1].lower() in img_ext
]

# count label txt files
labels = [
    f for f in os.listdir(LBL_DIR)
    if f.endswith(".txt")
]

print("========== DATASET COUNT ==========")
print(f"Images folder: {IMG_DIR}")
print(f"Labels folder: {LBL_DIR}")
print("-----------------------------------")
print(f"Number of images : {len(images)}")
print(f"Number of labels : {len(labels)}")
print("-----------------------------------")

# check mismatches
missing_labels = []
missing_images = []

image_names = {os.path.splitext(f)[0] for f in images}
label_names = {os.path.splitext(f)[0] for f in labels}

for img in image_names:
    if img not in label_names:
        missing_labels.append(img)

for lbl in label_names:
    if lbl not in image_names:
        missing_images.append(lbl)

print(f"Images without labels : {len(missing_labels)}")
print(f"Labels without images : {len(missing_images)}")

if missing_labels:
    print("\nExample missing labels:", missing_labels[:10])

if missing_images:
    print("\nExample missing images:", missing_images[:10])
