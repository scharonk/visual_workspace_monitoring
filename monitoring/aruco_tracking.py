import cv2
import numpy as np

from realsense_stream import (
    create_realsense_pipeline,
    get_color_frame,
    get_color_intrinsics,
    intrinsics_to_opencv,
    debug_print_intrinsics,
)

# --- Roboter-Definition mit INDIVIDUELLEN Eigenschaften ---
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
    """
    Detektiert Roboter mit VERSCHIEDENEN Dictionary-Typen und Größen.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    robots_detected = {}

    for robot_id, robot_info in ROBOTERS.items():
        # Dictionary pro Roboter laden
        aruco_dict = cv2.aruco.getPredefinedDictionary(robot_info["dict"])
        detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())

        # Nur diesen spezifischen Marker suchen
        corners, ids, _ = detector.detectMarkers(gray)

        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)

            for marker_corners, marker_id in zip(corners, ids.flatten()):
                if marker_id == robot_id:
                    # Pose mit INDIVIDUELLER Markergröße schätzen
                    marker_length = robot_info["marker_length"]
                    half = marker_length / 2
                    obj_points = np.array([
                        [-half,  half, 0],
                        [ half,  half, 0],
                        [ half, -half, 0],
                        [-half, -half, 0]
                    ], dtype=np.float32)
                    img_points = marker_corners[0].astype(np.float32)
                    _, rvec, tvec = cv2.solvePnP(
                        obj_points, img_points, camera_matrix, dist_coeffs
                    )
                    rvec = rvec.flatten()
                    tvec = tvec.flatten()

                    # Farbige Achsen zeichnen
                    axis_color = robot_info["color"]
                    cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs,
                                      rvec, tvec, marker_length, 3)

                    # Schwerpunkt
                    pts = marker_corners[0]
                    cx = int(pts[:, 0].mean())
                    cy = int(pts[:, 1].mean())
                    cv2.circle(frame, (cx, cy), 8, axis_color, -1)

                    # Text mit Details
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


def main():
    print("Starte Multi-Type ArUco Tracking (1920x1080)... (q=Quit)")

    pipeline, profile = create_realsense_pipeline()
    intr = get_color_intrinsics(profile)
    debug_print_intrinsics(intr)

    camera_matrix, dist_coeffs = intrinsics_to_opencv(intr)

    try:
        while True:
            frame = get_color_frame(pipeline)
            if frame is None:
                continue

            annotated_frame, robots = detect_robots_pose(frame.copy(), camera_matrix, dist_coeffs)

            # Status
            status = f"Roboter erkannt: {len(robots)}/{len(ROBOTERS)}"
            cv2.putText(annotated_frame, status,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2)

            # Detaillierte Positionen
            y_offset = 60
            for robot_id, data in robots.items():
                robot_name = ROBOTERS[robot_id]["name"]
                tvec = data["tvec"]
                info = f"{robot_name} (ID{robot_id}): {tvec[0]:.3f}m {tvec[1]:.3f}m {tvec[2]:.3f}m"
                cv2.putText(annotated_frame, info,
                            (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            ROBOTERS[robot_id]["color"], 1)
                y_offset += 25

            cv2.imshow("Multi-Type ArUco: Verschiedene Größen/Dicts", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
