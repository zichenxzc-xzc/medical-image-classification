# train YOLOv8n-cls classifier on the folder-per-class dataset (15 classes: 14 findings + normal)
from ultralytics import YOLO

print("Loading model")
model = YOLO('yolov8n-cls.pt') #pretrained on ImageNet

print("Starting training")
model.train(
    data='path/to/classification_data', #folder with train/ and val/ subfolders
    epochs=50,
    imgsz=224,
    batch=32,
    device=0,
    project='runs',
    name='classify',
    plots=True,
    save=True,
    verbose=True,
    workers=4,
    amp=False,
    optimizer='SGD',
    lr0=0.01,
    momentum=0.937
)
print("Training completed!")
