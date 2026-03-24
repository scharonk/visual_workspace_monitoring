import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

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

ROBOTERS = {
    # Opentrons: z.B. 6x6_250, ID 4, 19.5mm
    4: {
        "name": "Opentrons",
        "dict": cv2.aruco.DICT_4X4_250,
        "marker_length": 0.0195,  # 19.5 mm
        "color": (0, 255, 0)     # Grün
    },
    # Zweiter Roboter: z.B. 4x4_250, ID 0, 25mm
    0: {
        "name": "Denso",    # <-- Name anpassen
        "dict": cv2.aruco.DICT_4X4_250,  # <-- Dictionary-Typ
        "marker_length": 0.04,  # 40 mm <-- Größe
        "color": (0, 0, 255)     # Rot
    }
}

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

WELLPLATE_MODEL_PATH = "runs/detect/train5/weights/best.pt" 
WELLPLATE_CONF = 0.5
DISPLAY_MAX_WIDTH = 1280    
DISPLAY_MAX_HEIGHT = 720

def load_wellplate_model():
    model_path = Path(WELLPLATE_MODEL_PATH)
    if not model_path.exists():
        raise FileNotFoundError(f"Wellplate-Modell nicht gefunden: {model_path}")
    model = YOLO(model_path)
    print("Wellplate-Modell geladen.")
    print("Klassen:", model.names)
    return model

def detect_wellplates(frame, model, conf=WELLPLATE_CONF, depth_frame=None, rs_intr=None):
    results = model.predict(
        source=frame,
        imgsz=640,
        conf=conf,
        verbose=False,
        device="cpu",
    )
    annotated = results[0].plot()
    boxes = results[0].boxes
    detections = []

    if boxes is not None:
        class_names = model.names
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            cls_name = class_names[cls_id]

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            info = f"{cls_name} {conf:.2f}"
            cv2.putText(annotated, info,
                        (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (255, 255, 0), 2)
            cv2.circle(annotated, (center_x, center_y), 5, (255, 0, 255), -1)

            detections.append({
                "class": cls_name,
                "conf": conf,
                "bbox_xyxy": (float(x1), float(y1), float(x2), float(y2)),
                "center": (center_x, center_y),
                "tvec": (
                    pixel_to_3d(center_x, center_y, depth_frame, rs_intr)
                    if depth_frame is not None and rs_intr is not None
                    else None
                ),
            })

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

    try:
        frame_idx = 0
        while True:
            frame, depth_frame = get_aligned_frames(pipeline, aligner)
            if frame is None or depth_frame is None:
                continue
            frame_idx += 1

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
