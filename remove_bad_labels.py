import os

img_dir = "wood_dataset/images/train"
lbl_dir = "wood_dataset/labels/train"

for lbl_file in os.listdir(lbl_dir):
    lbl_path = os.path.join(lbl_dir, lbl_file)
    img_path = os.path.join(img_dir, lbl_file.replace(".txt", ".jpg"))

    # Remove empty labels
    with open(lbl_path) as f:
        if len(f.readlines()) == 0:
            os.remove(lbl_path)
            if os.path.exists(img_path):
                os.remove(img_path)
            continue

    # Remove labels without images
    if not os.path.exists(img_path):
        os.remove(lbl_path)
