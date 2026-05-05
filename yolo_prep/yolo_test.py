from ultralytics import YOLO

# Load your custom model
model = YOLO("custom_yolov8s.pt")

# Run inference to detect your custom classes
results = model.predict("yolo_prep/dataset_old/_merged/images/dataset_old_left_camera_frame0638_jpg.rf.8nkooeGXgsaUzoRRl9zl.jpg")

# Save result image instead of showing (no display available on remote)
output_path = "yolo_prep/result.jpg"
results[0].save(filename=output_path)
print(f"Detections: {results[0].boxes}")
