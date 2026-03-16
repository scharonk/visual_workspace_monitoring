from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")
results = model("test_image.jpg")
results[0].show()
