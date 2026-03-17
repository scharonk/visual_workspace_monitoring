from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # download pretrained weights automatically
model.train(data="data.yaml", epochs=50, imgsz=640, batch=16)
