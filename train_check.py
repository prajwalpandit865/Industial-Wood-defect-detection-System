from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # your file
print(model.info())
