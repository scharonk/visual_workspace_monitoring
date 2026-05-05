import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path

from realsense_stream import (
    create_realsense_pipeline,
    get_color_frame,
    get_color_intrinsics,
    debug_print_intrinsics,
)

# YOLO Wellplate-Parameter
WELLPLATE_MODEL_PATH = "yolo_prep\\runs\\detect\\prep_train22\\weights\\best.pt"
WELLPLATE_CONF = 0.5

def test_wellplate_model():
    model_path = Path(WELLPLATE_MODEL_PATH)
    if not model_path.exists():
        print(f"Modell nicht gefunden: {model_path}")
        print("Bitte WELLPLATE_MODEL_PATH auf den korrekten Pfad setzen!")
        return

    print(f"Lade Wellplate-Modell: {model_path}")
    model = YOLO(model_path)

    class_names = model.names
    print(f"Gefundene Klassen: {list(class_names.values())}")

    pipeline, profile = create_realsense_pipeline()
    intr = get_color_intrinsics(profile)
    debug_print_intrinsics(intr)

    wellplates_detected = 0
    frame_count = 0

    try:
        while True:
            frame = get_color_frame(pipeline)
            if frame is None:
                continue

            frame_count += 1

            results = model.predict(
                source=frame,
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
                    cls_name = class_names[cls_id]

                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)

                    info = f"{cls_name} {conf:.2f}"
                    cv2.putText(annotated_frame, info,
                                (int(x1), int(y1) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (255, 255, 0), 2)

                    cv2.circle(annotated_frame, (center_x, center_y), 5, (255, 0, 255), -1)

                status = f"Frames: {frame_count} | Wellplates: {wellplates_detected} | Aktuell: {num_detections}"
                cv2.putText(annotated_frame, status,
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 255, 255), 2)

            else:
                cv2.putText(annotated_frame, f"Frame {frame_count}: Keine Wellplates (conf>{WELLPLATE_CONF})",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.imshow("Wellplate YOLO Livestream Test (1920x1080)", annotated_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
    
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

        fps_avg = frame_count / (wellplates_detected + 1) if wellplates_detected > 0 else 0
        print(f"\nStatistik:")
        print(f"Verarbeitete Frames: {frame_count}")
        print(f"Wellplates erkannt:  {wellplates_detected}")
        print(f"Durchschnitt FPS:    {fps_avg:.1f}")


if __name__ == "__main__":
    print("Wellplate YOLO Livestream Test")
    print("================================")
    test_wellplate_model()
