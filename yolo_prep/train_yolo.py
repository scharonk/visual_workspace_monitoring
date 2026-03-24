from ultralytics import YOLO

model = YOLO("runs/detect/train3/weights/best.pt")  # download pretrained weights automatically
model.train(data="yolo_prep/data.yaml", epochs=50, imgsz=640, batch=16)
