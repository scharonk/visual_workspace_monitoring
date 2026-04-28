import shutil
from pathlib import Path

from split_data import split_dataset, write_data_yaml
from train_yolo import train_model

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Edit these values when running this file directly from VS Code.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_CAPTURE_ROOTS = [PROJECT_ROOT / "dataset"]
DEFAULT_DATASET_ROOT = SCRIPT_DIR / "dataset"
DEFAULT_MERGED_ROOT = SCRIPT_DIR / "dataset" / "_merged"
DEFAULT_TRAIN_RATIO = 0.8
DEFAULT_SEED = 42
DEFAULT_CLASSES_FILE = PROJECT_ROOT / "dataset" / "classes.txt"
DEFAULT_MODEL = str(SCRIPT_DIR / "yolov8n.pt")
DEFAULT_EPOCHS = 20
DEFAULT_IMGSZ = 640
DEFAULT_BATCH = 64
DEFAULT_PROJECT = SCRIPT_DIR / "runs" / "detect"
DEFAULT_RUN_NAME = "prep_train"
DEFAULT_DEVICE = "0"
DEFAULT_SKIP_TRAIN = False
DEFAULT_BEST_MODEL_TARGET = PROJECT_ROOT / "best.pt"


def discover_capture_pairs(root: Path):
    pairs = []

    direct_images = root / "images"
    direct_labels = root / "labels"
    if direct_images.is_dir() and direct_labels.is_dir():
        pairs.append((direct_images, direct_labels))

    for path in root.rglob("*"):
        if not path.is_dir():
            continue
        images_dir = path / "images"
        labels_dir = path / "labels"
        if images_dir.is_dir() and labels_dir.is_dir():
            pair = (images_dir, labels_dir)
            if pair not in pairs:
                pairs.append(pair)

    return pairs


def merge_capture_data(capture_roots, merged_images: Path, merged_labels: Path, clean: bool = True):
    if clean and merged_images.exists():
        shutil.rmtree(merged_images)
    if clean and merged_labels.exists():
        shutil.rmtree(merged_labels)

    merged_images.mkdir(parents=True, exist_ok=True)
    merged_labels.mkdir(parents=True, exist_ok=True)

    copied = 0
    missing_labels = 0

    for capture_root in capture_roots:
        for images_dir, labels_dir in discover_capture_pairs(capture_root):
            capture_prefix = images_dir.parent.name

            for image_path in images_dir.rglob("*"):
                if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTS:
                    continue

                rel_image = image_path.relative_to(images_dir)
                rel_label = rel_image.with_suffix(".txt")
                label_path = labels_dir / rel_label
                if not label_path.exists():
                    label_path = labels_dir / f"{image_path.stem}.txt"

                if not label_path.exists():
                    missing_labels += 1
                    continue

                merged_stem = f"{capture_prefix}_{image_path.stem}"
                target_image = merged_images / f"{merged_stem}{image_path.suffix.lower()}"
                target_label = merged_labels / f"{merged_stem}.txt"

                suffix = 1
                while target_image.exists() or target_label.exists():
                    target_image = merged_images / f"{merged_stem}_{suffix}{image_path.suffix.lower()}"
                    target_label = merged_labels / f"{merged_stem}_{suffix}.txt"
                    suffix += 1

                shutil.copy2(image_path, target_image)
                shutil.copy2(label_path, target_label)
                copied += 1

    if copied == 0:
        raise ValueError("No valid image/label pairs were found in the provided capture roots.")

    return {"copied": copied, "missing_labels": missing_labels}


def load_class_names(classes_file: Path):
    if not classes_file.exists():
        raise FileNotFoundError(f"Classes file not found: {classes_file}")

    class_names = []
    for line in classes_file.read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if value and not value.startswith("#"):
            class_names.append(value)

    if not class_names:
        raise ValueError(
            f"No class names found in {classes_file}. Add one class per line in dataset/classes.txt."
        )

    return class_names


def replace_best_model(project: Path, run_name: str, target_best: Path):
    trained_best = project / run_name / "weights" / "best.pt"
    if not trained_best.exists():
        raise FileNotFoundError(f"Trained best model not found: {trained_best}")

    shutil.copy2(trained_best, target_best)
    print(f"Updated root best model: {target_best}")


def main():
    capture_roots = [path.resolve() for path in DEFAULT_CAPTURE_ROOTS]
    merged_images = DEFAULT_MERGED_ROOT / "images"
    merged_labels = DEFAULT_MERGED_ROOT / "labels"
    class_names = load_class_names(DEFAULT_CLASSES_FILE)

    merged_stats = merge_capture_data(capture_roots, merged_images, merged_labels, clean=True)
    print(f"Merged pairs: {merged_stats['copied']}")
    print(f"Missing labels skipped while merging: {merged_stats['missing_labels']}")

    split_stats = split_dataset(
        images_dir=merged_images,
        labels_dir=merged_labels,
        dataset_root=DEFAULT_DATASET_ROOT,
        train_ratio=DEFAULT_TRAIN_RATIO,
        seed=DEFAULT_SEED,
        clean=True,
    )
    print(f"Train split: {split_stats['train_count']} | Val split: {split_stats['val_count']}")

    data_yaml = write_data_yaml(DEFAULT_DATASET_ROOT, class_names)
    print(f"Data config: {data_yaml}")

    if not DEFAULT_SKIP_TRAIN:
        train_model(
            data_yaml=data_yaml,
            model_path=DEFAULT_MODEL,
            epochs=DEFAULT_EPOCHS,
            imgsz=DEFAULT_IMGSZ,
            batch=DEFAULT_BATCH,
            project=DEFAULT_PROJECT,
            name=DEFAULT_RUN_NAME,
            device=DEFAULT_DEVICE,
            cache=True,
            workers=8,
        )
        replace_best_model(DEFAULT_PROJECT, DEFAULT_RUN_NAME, DEFAULT_BEST_MODEL_TARGET)


if __name__ == "__main__":
    main()
