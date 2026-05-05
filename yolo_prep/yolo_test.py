from ultralytics import YOLO

# Load your custom model
model = YOLO("custom_yolov8s.pt")

# Run inference to detect your custom classes
results = model.predict("yolo_prep/dataset_old/_merged/images/dataset_old_image58.png")

# Show results
results[0].show()