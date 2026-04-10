import os
import random
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Edit these values when running this file directly from VS Code.
DEFAULT_IMAGES_DIR = Path("yolo_prep/dataset/_merged/images")
DEFAULT_LABELS_DIR = Path("yolo_prep/dataset/_merged/labels")
DEFAULT_DATASET_ROOT = Path("yolo_prep/dataset")
DEFAULT_TRAIN_RATIO = 0.8
DEFAULT_SEED = 42
DEFAULT_CLEAN = True
DEFAULT_CLASS_NAMES = ["microplate"]
DEFAULT_WRITE_DATA_YAML = True


def gather_image_label_pairs(images_dir: Path, labels_dir: Path):
    pairs = []
    missing_labels = 0

    for image_path in sorted(images_dir.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTS:
            continue

        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            missing_labels += 1
            continue

        pairs.append((image_path, label_path))

    return pairs, missing_labels


def split_dataset(
    images_dir: Path,
    labels_dir: Path,
    dataset_root: Path,
    train_ratio: float = 0.8,
    seed: int = 42,
    clean: bool = False,
):
    pairs, missing_labels = gather_image_label_pairs(images_dir, labels_dir)
    if not pairs:
        raise ValueError("No valid image/label pairs found.")

    rng = random.Random(seed)
    rng.shuffle(pairs)

    split_idx = int(train_ratio * len(pairs))
    train_pairs = pairs[:split_idx]
    val_pairs = pairs[split_idx:]

    for subset, subset_pairs in (("train", train_pairs), ("val", val_pairs)):
        images_out = dataset_root / subset / "images"
        labels_out = dataset_root / subset / "labels"

        if clean and images_out.exists():
            shutil.rmtree(images_out)
        if clean and labels_out.exists():
            shutil.rmtree(labels_out)

        images_out.mkdir(parents=True, exist_ok=True)
        labels_out.mkdir(parents=True, exist_ok=True)

        for image_path, label_path in subset_pairs:
            shutil.copy2(image_path, images_out / image_path.name)
            shutil.copy2(label_path, labels_out / label_path.name)

    return {
        "total_pairs": len(pairs),
        "missing_labels": missing_labels,
        "train_count": len(train_pairs),
        "val_count": len(val_pairs),
    }


def write_data_yaml(dataset_root: Path, class_names):
    data_yaml = dataset_root.parent / "data.yaml"
    names_as_yaml = ", ".join([f'"{name}"' for name in class_names])
    content = (
        f"train: {dataset_root.as_posix()}/train/images\n"
        f"val:   {dataset_root.as_posix()}/val/images\n\n"
        f"nc: {len(class_names)}\n"
        f"names: [{names_as_yaml}]\n"
    )
    data_yaml.write_text(content, encoding="utf-8")
    return data_yaml


def main():
    stats = split_dataset(
        images_dir=DEFAULT_IMAGES_DIR,
        labels_dir=DEFAULT_LABELS_DIR,
        dataset_root=DEFAULT_DATASET_ROOT,
        train_ratio=DEFAULT_TRAIN_RATIO,
        seed=DEFAULT_SEED,
        clean=DEFAULT_CLEAN,
    )

    print(f"Pairs used: {stats['total_pairs']}")
    print(f"Missing labels skipped: {stats['missing_labels']}")
    print(f"Train: {stats['train_count']} | Val: {stats['val_count']}")

    if DEFAULT_WRITE_DATA_YAML:
        data_yaml = write_data_yaml(DEFAULT_DATASET_ROOT, DEFAULT_CLASS_NAMES)
        print(f"Wrote: {data_yaml}")


if __name__ == "__main__":
    main()
