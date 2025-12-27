from ultralytics import YOLO

# Load last trained weights
model = YOLO(r"C:\Users\Prajwal Pandit\Documents\AUTOMATED  INDUSTRIAL  DEFECT  DETECTION  USING  MACHINE LEARNING\runs\detect\train4\weights\last.pt")

# Start NEW training run (not resume)
model.train(
    data=r"C:\Users\Prajwal Pandit\Documents\AUTOMATED  INDUSTRIAL  DEFECT  DETECTION  USING  MACHINE LEARNING\wood.yaml",
    epochs=15,         # train 15 more epochs
    imgsz=640,
    batch=4,           # CPU safe
    device="cpu",      # CPU only
    resume=False       # ❗ must be False, because previous run is complete
)
