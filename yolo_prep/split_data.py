import os, shutil, random

images = os.listdir("dataset_prep/images/train")
random.shuffle(images)
split = int(0.7 * len(images))
train, val = images[:split], images[split:]

for subset, files in [("train", train), ("val", val)]:
    os.makedirs(f"dataset/{subset}/images", exist_ok=True)
    os.makedirs(f"dataset/{subset}/labels", exist_ok=True)
    for f in files:
        stem = os.path.splitext(f)[0]
        shutil.copy(f"dataset_prep/images/train/{f}", f"dataset/{subset}/images/{f}")
        shutil.copy(f"dataset_prep/labels/train/{stem}.txt", f"dataset/{subset}/labels/{stem}.txt")
