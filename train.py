from ultralytics import YOLO

# Load YOLOv8 nano model (fastest)
model = YOLO("yolov8n.pt")

# Train
model.train(
    data="wood.yaml",   # your dataset
    epochs=5,           # ONLY 5 EPOCHS
    imgsz=640,          # resolution (default)
    batch=8,            # small batch for low GPU/CPU
    workers=0,          # avoid dataloader deadlocks on Windows
    device="cpu"        # remove if you have GPU
)

print("Training finished!")
