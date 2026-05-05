import json
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

from marker_config import load_robot_markers

from realsense_stream import (
    create_realsense_pipeline,
    get_color_frame,
    get_color_intrinsics,
    intrinsics_to_opencv,
    debug_print_intrinsics,
    create_depth_aligner,
    get_aligned_frames,
    pixel_to_3d,
)

# -------------------------------
# Roboter mit unterschiedlichen Markern
# -------------------------------

ROBOTERS = load_robot_markers()

def detect_robots_pose(frame, camera_matrix, dist_coeffs):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    robots_detected = {}

    for robot_id, robot_info in ROBOTERS.items():
        aruco_dict = cv2.aruco.getPredefinedDictionary(robot_info["dict"])
        detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
        corners, ids, _ = detector.detectMarkers(gray)

        if ids is None:
            continue

        cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        for marker_corners, marker_id in zip(corners, ids.flatten()):
            if marker_id == robot_id:
                marker_length = robot_info["marker_length"]
                half = marker_length / 2
                obj_points = np.array([
                    [-half,  half, 0],
                    [ half,  half, 0],
                    [ half, -half, 0],
                    [-half, -half, 0]
                ], dtype=np.float32)
                img_points = marker_corners[0].astype(np.float32)
                _, rvec, tvec = cv2.solvePnP(obj_points, img_points, camera_matrix, dist_coeffs)
                rvec = rvec.flatten()
                tvec = tvec.flatten()

                axis_color = robot_info["color"]
                cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs,
                                  rvec, tvec, marker_length)

                pts = marker_corners[0]
                cx = int(pts[:, 0].mean())
                cy = int(pts[:, 1].mean())
                cv2.circle(frame, (cx, cy), 8, axis_color, -1)

                text = f"{robot_info['name']} ID:{robot_id} t=({tvec[0]:.3f},{tvec[1]:.3f},{tvec[2]:.3f})m"
                cv2.putText(frame, text,
                            (cx + 10, cy - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            axis_color, 2)

                robots_detected[robot_id] = {
                    "tvec": tvec,
                    "rvec": rvec,
                    "center": (cx, cy),
                    "marker_length": marker_length
                }

    return frame, robots_detected


# -------------------------------
# YOLO für Wellplates
# -------------------------------

WELLPLATE_MODEL_PATH = "best.pt"
WELLPLATE_CONF = 0.5
DISPLAY_MAX_WIDTH = 1280    
DISPLAY_MAX_HEIGHT = 720

SLOT_MAP_PATH = Path(__file__).resolve().parent / "opentrons_slot_map.json"
OPENTRONS_ROBOT_ID = 4   # ArUco marker ID for the Opentrons robot


def load_slot_map(path: Path = SLOT_MAP_PATH):
    """Load Opentrons slot positions (mm) from JSON and convert to metres."""
    data = json.loads(path.read_text(encoding="utf-8"))
    slots = []
    for slot in data["slots"]:
        pos_mm = slot["position_mm"]
        # Convert mm → m and keep as (x, y, z) in robot-base frame
        slots.append({
            "id": slot["id"],
            "pos_m": np.array(pos_mm, dtype=np.float32) / 1000.0,
        })
    return slots


def draw_slot_overlay(frame, robots_detected, camera_matrix, dist_coeffs, slots,
                      robot_id=OPENTRONS_ROBOT_ID):
    """
    Project Opentrons slot positions onto the camera frame.
    Slots are in the robot-base frame (metres); rvec/tvec from solvePnP transforms
    the robot-base frame into the camera frame.
    """
    if robot_id not in robots_detected:
        return frame

    robot = robots_detected[robot_id]
    rvec = robot["rvec"].reshape(3, 1).astype(np.float64)
    tvec = robot["tvec"].reshape(3, 1).astype(np.float64)

    for slot in slots:
        obj_pt = slot["pos_m"].reshape(1, 1, 3).astype(np.float64)
        img_pts, _ = cv2.projectPoints(obj_pt, rvec, tvec, camera_matrix, dist_coeffs)
        px, py = int(img_pts[0, 0, 0]), int(img_pts[0, 0, 1])

        h, w = frame.shape[:2]
        if not (0 <= px < w and 0 <= py < h):
            continue  # projected outside the frame

        cv2.circle(frame, (px, py), 12, (0, 255, 255), 2)
        cv2.circle(frame, (px, py), 3, (0, 255, 255), -1)
        cv2.putText(frame, f"Slot {slot['id']}",
                    (px + 14, py - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

    return frame

def load_wellplate_model():
    model_path = Path(WELLPLATE_MODEL_PATH)
    if not model_path.exists():
        raise FileNotFoundError(f"Wellplate-Modell nicht gefunden: {model_path}")
    model = YOLO(model_path)
    print("Wellplate-Modell geladen.")
    print("Klassen:", model.names)
    return model


def _segment_detection_fallback(frame, bbox_xyxy):
    """
    Fallback-Segmentierung innerhalb der YOLO-Bounding-Box,
    falls das Modell selbst keine Masken liefert.
    """
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))

    if x2 - x1 < 8 or y2 - y1 < 8:
        return None

    roi = frame[y1:y2, x1:x2]
    mask = np.zeros(roi.shape[:2], np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    rect = (1, 1, max(1, roi.shape[1] - 2), max(1, roi.shape[0] - 2))

    try:
        cv2.grabCut(roi, mask, rect, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None

    fg_mask = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
        1,
        0,
    ).astype(np.uint8)

    if not np.any(fg_mask):
        return None

    full_mask = np.zeros((height, width), dtype=np.uint8)
    full_mask[y1:y2, x1:x2] = fg_mask
    return full_mask


def _mask_to_center_and_contour(mask, frame_shape):
    if mask is None:
        return None, None, 0

    binary = np.asarray(mask)
    if binary.ndim > 2:
        binary = np.squeeze(binary)
    if binary.ndim != 2:
        return None, None, 0

    if binary.shape != frame_shape[:2]:
        binary = cv2.resize(
            binary.astype(np.float32),
            (frame_shape[1], frame_shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    binary = (binary > 0.5).astype(np.uint8)
    if not np.any(binary):
        return None, None, 0

    kernel = np.ones((5, 5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, int(binary.sum())

    contour = max(contours, key=cv2.contourArea)
    moments = cv2.moments(contour)
    if moments["m00"] != 0:
        center = (
            int(moments["m10"] / moments["m00"]),
            int(moments["m01"] / moments["m00"]),
        )
    else:
        x, y, w, h = cv2.boundingRect(contour)
        center = (x + w // 2, y + h // 2)

    return center, contour, int(cv2.contourArea(contour))


def detect_wellplates(frame, model, conf=WELLPLATE_CONF, depth_frame=None, rs_intr=None):
    results = model.predict(
        source=frame,
        imgsz=640,
        conf=conf,
        verbose=False,
        device="cpu",
    )
    result = results[0]
    annotated = result.plot()
    boxes = result.boxes
    masks = result.masks.data if result.masks is not None else None
    detections = []

    if boxes is not None:
        class_names = model.names
        overlay = annotated.copy()

        for idx, box in enumerate(boxes):
            cls_id = int(box.cls[0])
            score = float(box.conf[0])
            cls_name = class_names[cls_id]

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            bbox_center = (int((x1 + x2) / 2), int((y1 + y2) / 2))

            raw_mask = None
            if masks is not None and idx < len(masks):
                raw_mask = masks[idx].cpu().numpy()
            else:
                raw_mask = _segment_detection_fallback(frame, (x1, y1, x2, y2))

            center, contour, area_px = _mask_to_center_and_contour(raw_mask, frame.shape)
            if center is None:
                center = bbox_center

            if contour is not None and len(contour) >= 3:
                cv2.drawContours(overlay, [contour], -1, (0, 200, 255), thickness=cv2.FILLED)
                cv2.drawContours(annotated, [contour], -1, (0, 170, 255), 2)

            info = f"{cls_name} {score:.2f}"
            cv2.putText(
                annotated,
                info,
                (int(x1), int(y1) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 0),
                2,
            )
            cv2.circle(annotated, center, 6, (255, 0, 255), -1)
            cv2.putText(
                annotated,
                f"mid={center}",
                (center[0] + 10, center[1] + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 255),
                2,
            )

            detections.append({
                "class": cls_name,
                "conf": score,
                "bbox_xyxy": (float(x1), float(y1), float(x2), float(y2)),
                "bbox_center": bbox_center,
                "center": center,
                "mask_area_px": area_px,
                "tvec": (
                    pixel_to_3d(center[0], center[1], depth_frame, rs_intr)
                    if depth_frame is not None and rs_intr is not None
                    else None
                ),
            })

        annotated = cv2.addWeighted(overlay, 0.2, annotated, 0.8, 0)

    return annotated, detections


def resize_for_display(frame, max_width=DISPLAY_MAX_WIDTH, max_height=DISPLAY_MAX_HEIGHT):
    """
    Skaliert nur für die Anzeige herunter (Verhältnis bleibt erhalten).
    Die eigentliche Verarbeitung läuft weiterhin auf voller Auflösung.
    """
    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)

    if scale >= 1.0:
        return frame

    new_size = (int(width * scale), int(height * scale))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


# -------------------------------
# Hauptloop: ArUco + Wellplate-YOLO
# -------------------------------

def main():
    print("Starte ArUco Multi-Roboter + Wellplate-YOLO Livestream (q=Quit)")
    window_name = "Sterilbank: Roboter (ArUco) + Wellplates (YOLO)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    pipeline, profile = create_realsense_pipeline(enable_depth=True)
    intr = get_color_intrinsics(profile)
    debug_print_intrinsics(intr)
    camera_matrix, dist_coeffs = intrinsics_to_opencv(intr)

    wellplate_model = load_wellplate_model()
    aligner = create_depth_aligner()
    slots = load_slot_map()

    try:
        frame_idx = 0
        while True:
            frame, depth_frame = get_aligned_frames(pipeline, aligner)
            new_frame = get_color_frame(pipeline)
            if frame is None or depth_frame is None:
                continue
            frame_idx += 1
            
            model = load_wellplate_model()
            
            results = model.predict(
                source=new_frame,
                imgsz=640,
                conf=WELLPLATE_CONF,
                verbose=False,
                device="cpu",
            )

            annotated_frame = results[0].plot()

            boxes = results[0].boxes
            if boxes is not None:
                num_detections = len(boxes)
                wellplates_detected += num_detections

                for box in boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    class_names = model.names
                    cls_name = class_names[cls_id]

                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)

                    info = f"{cls_name} {conf:.2f}"
                    cv2.putText(annotated_frame, info,
                                (int(x1), int(y1) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (255, 255, 0), 2)

            # 1) Roboter-Pose
            frame_robots, robots = detect_robots_pose(frame.copy(), camera_matrix, dist_coeffs)

            # 2) Wellplates
            frame_wellplate, wellplates = detect_wellplates(
                frame.copy(), wellplate_model, conf=WELLPLATE_CONF,
                depth_frame=depth_frame, rs_intr=intr,
            )

            # 3) Kombination: YOLO-Bild als Basis, Roboter-Overlays drüber
            combined = frame_wellplate
            overlay = frame_robots
            alpha = 0.5
            combined = cv2.addWeighted(combined, 1.0, overlay, alpha, 0)

            # 4) Slot-Overlay (nur wenn Opentrons sichtbar)
            combined = draw_slot_overlay(combined, robots, camera_matrix, dist_coeffs, slots)

            # Statuszeile
            status = f"Roboter: {len(robots)}/{len(ROBOTERS)} | Wellplates: {len(wellplates)}"
            cv2.putText(combined, status,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2)

            # Optional: Wellplate-Zentren auflisten
            y = 60
            for wp in wellplates[:3]:
                if wp.get("tvec") is not None:
                    t = wp["tvec"]
                    text = f"{wp['class']} 3D=({t[0]:.3f},{t[1]:.3f},{t[2]:.3f})m"
                else:
                    text = f"{wp['class']} @ {wp['center']}"
                cv2.putText(combined, text,
                            (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (255, 255, 0), 1)
                y += 20

            # Anzeige nur verkleinern, damit das Fenster auf den Bildschirm passt.
            display_frame = resize_for_display(combined)
            cv2.resizeWindow(window_name, display_frame.shape[1], display_frame.shape[0])
            cv2.imshow(window_name, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print("Beendet.")


if __name__ == "__main__":
    main()
