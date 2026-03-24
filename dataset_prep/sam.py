from ultralytics import SAM
import cv2
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def resolve_sam_checkpoint() -> Path:
    """Find a usable SAM checkpoint and fail fast on Git LFS pointer stubs."""
    candidates = [
        Path("sam_b.pt"),
        Path("sam_vit_b_01ec64.pth"),
        Path("dataset_prep/sam_b.pt"),
    ]

    for ckpt in candidates:
        if not ckpt.exists() or not ckpt.is_file():
            continue
        first_line = ckpt.read_text(encoding="utf-8", errors="ignore").splitlines()[:1]
        if first_line and first_line[0].startswith("version https://git-lfs.github.com/spec/v1"):
            raise RuntimeError(
                f"Checkpoint '{ckpt}' is a Git LFS pointer, not model data. "
                "Run 'git lfs pull' in the repository root and try again."
            )
        return ckpt

    raise FileNotFoundError(
        "No SAM checkpoint found. Expected one of: sam_b.pt, sam_vit_b_01ec64.pth, dataset_prep/sam_b.pt"
    )


# Load a model
model = SAM(str(resolve_sam_checkpoint()))

# Display model information (optional)
model.info()

IMG_DIR = Path("dataset_prep/images/unlabeled")
OUT_ROOT = Path("dataset_prep")
OUT_IMG = OUT_ROOT / "images/train"
OUT_LBL = OUT_ROOT / "labels/train"
OUT_IMG.mkdir(parents=True, exist_ok=True)
OUT_LBL.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {
    0: "wellplate",
    1: "pipette",
    2: "scissors",
    3: "other"
}

if not IMG_DIR.exists():
    print(f"Image folder not found: {IMG_DIR}")
    raise SystemExit(1)

img_paths = [
    p for p in sorted(IMG_DIR.iterdir())
    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
]

if not img_paths:
    print(f"No images found in: {IMG_DIR}")
    raise SystemExit(1)

saved_count = 0
skipped_count = 0

for n, img_path in enumerate(img_paths, start=1):
    print(f"\n[{n}/{len(img_paths)}] Processing: {img_path.name}")

    img = cv2.imread(str(img_path))
    if img is None:
        print("Could not read image, skipped.")
        skipped_count += 1
        continue

    # Run inference
    results = model(str(img_path), verbose=False)
    r = results[0]

    if r.masks is None or r.masks.xy is None or len(r.masks.xy) == 0:
        print("No masks found, skipped.")
        skipped_count += 1
        continue

    preview = img.copy()

    # Build candidate boxes from mask polygons
    boxes = []
    for i, poly in enumerate(r.masks.xy):
        x, y, w, h = cv2.boundingRect(poly.astype("int32"))
        boxes.append((i, x, y, w, h))
        cv2.rectangle(preview, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(preview, str(i), (x, max(20, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Show all SAM boxes with indices
    cv2.imshow("SAM proposals (indices on boxes)", preview)
    cv2.waitKey(1)

    print(f"Found {len(boxes)} segments.")
    print("Type indices to keep (e.g. 0,2,5), 'a' for all, empty to skip, 'q' to quit:")
    raw = input("> ").strip().lower()

    cv2.destroyAllWindows()

    if raw == "q":
        print("Stopping early by user request.")
        break

    if raw == "":
        print("Skipped.")
        skipped_count += 1
        continue

    if raw == "a":
        keep = set(range(len(boxes)))
    else:
        keep = set()
        for t in raw.split(","):
            t = t.strip()
            if t.isdigit():
                idx = int(t)
                if 0 <= idx < len(boxes):
                    keep.add(idx)

    if not keep:
        print("No valid indices selected, skipped.")
        skipped_count += 1
        continue

    print("\nAvailable classes:")
    for cid, cname in CLASS_NAMES.items():
        print(f"  {cid}: {cname}")

    # Assign class per kept mask
    mask_class = {}
    for idx in sorted(keep):
        while True:
            val = input(f"Class id for mask {idx}: ").strip()
            if val.isdigit() and int(val) in CLASS_NAMES:
                mask_class[idx] = int(val)
                break
            print("Invalid class id, try again.")

    # Save image
    out_img_path = OUT_IMG / img_path.name
    cv2.imwrite(str(out_img_path), img)

    # Save YOLO-seg label using selected masks only
    # format: class x1 y1 x2 y2 ... (normalized coordinates)
    label_lines = []
    for i, poly in enumerate(r.masks.xyn):
        if i not in keep:
            continue
        if poly is None or len(poly) < 3:
            continue
        cls_id = mask_class[i]
        coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in poly)
        label_lines.append(f"{cls_id} {coords}")

    out_lbl_path = OUT_LBL / f"{img_path.stem}.txt"
    out_lbl_path.write_text("\n".join(label_lines), encoding="utf-8")

    print(f"Saved image: {out_img_path}")
    print(f"Saved label: {out_lbl_path}")
    saved_count += 1

cv2.destroyAllWindows()
print(f"\nDone. Saved: {saved_count}, Skipped: {skipped_count}")