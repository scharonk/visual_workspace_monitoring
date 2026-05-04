"""
Visualize all validation images with ground truth polygons and YOLO predictions side by side.
Outputs one image per val sample into runs/val_viz/.
"""

from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# ── Config ────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

VAL_IMAGES_DIR = SCRIPT_DIR / "dataset" / "val" / "images"
VAL_LABELS_DIR = SCRIPT_DIR / "dataset" / "val" / "labels"
MODEL_PATH = PROJECT_ROOT / "best.pt"
OUTPUT_DIR = SCRIPT_DIR / "runs" / "val_viz"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

GT_COLOR = (0, 255, 0)    # green  – ground truth
PRED_COLOR = (0, 100, 255)  # orange – predictions
ALPHA = 0.25               # polygon fill opacity
# ──────────────────────────────────────────────────────────────────────────────


def load_gt_polygons(label_path: Path, img_w: int, img_h: int):
    """Return list of (class_id, np.array of pixel coords) from a YOLO-seg label."""
    polygons = []
    if not label_path.exists():
        return polygons
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        class_id = int(parts[0])
        coords = list(map(float, parts[1:]))
        pts = np.array(
            [[coords[i] * img_w, coords[i + 1] * img_h] for i in range(0, len(coords), 2)],
            dtype=np.int32,
        )
        polygons.append((class_id, pts))
    return polygons


def draw_polygons(img: np.ndarray, polygons, color, alpha: float):
    overlay = img.copy()
    for _, pts in polygons:
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(overlay, [pts], isClosed=True, color=color, thickness=2)
    return cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)


def draw_predictions(img: np.ndarray, result, color, alpha: float):
    overlay = img.copy()
    if result.masks is not None:
        for mask_xy in result.masks.xy:
            pts = mask_xy.astype(np.int32)
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(overlay, [pts], isClosed=True, color=color, thickness=2)
    elif result.boxes is not None:
        for box in result.boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
    return cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)


def make_side_by_side(left: np.ndarray, right: np.ndarray, label_l: str, label_r: str):
    h = max(left.shape[0], right.shape[0])
    pad_l = np.zeros((h - left.shape[0], left.shape[1], 3), dtype=np.uint8)
    pad_r = np.zeros((h - right.shape[0], right.shape[1], 3), dtype=np.uint8)
    left = np.vstack([left, pad_l])
    right = np.vstack([right, pad_r])

    divider = np.full((h, 4, 3), 200, dtype=np.uint8)
    combined = np.hstack([left, divider, right])

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(combined, label_l, (10, 24), font, 0.7, GT_COLOR, 2)
    cv2.putText(combined, label_r, (left.shape[1] + 14, 24), font, 0.7, PRED_COLOR, 2)
    return combined


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(MODEL_PATH))

    image_paths = sorted(
        p for p in VAL_IMAGES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )

    print(f"Processing {len(image_paths)} val images → {OUTPUT_DIR}")

    for i, img_path in enumerate(image_paths):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  [skip] could not read {img_path.name}")
            continue

        h, w = img.shape[:2]
        label_path = VAL_LABELS_DIR / f"{img_path.stem}.txt"

        # Ground truth side
        gt_polygons = load_gt_polygons(label_path, w, h)
        gt_img = draw_polygons(img.copy(), gt_polygons, GT_COLOR, ALPHA)

        # Prediction side
        results = model.predict(str(img_path), verbose=False)
        pred_img = draw_predictions(img.copy(), results[0], PRED_COLOR, ALPHA)

        combined = make_side_by_side(gt_img, pred_img, "Ground Truth", "Prediction")

        out_path = OUTPUT_DIR / f"{img_path.stem}.jpg"
        cv2.imwrite(str(out_path), combined, [cv2.IMWRITE_JPEG_QUALITY, 90])

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(image_paths)}")

    print(f"Done. Images saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
