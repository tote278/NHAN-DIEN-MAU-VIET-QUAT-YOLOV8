from ultralytics import YOLO
import os


DATA_YAML = r"D:\file moi\xu li anh\test123\data.yaml"
MODEL_NAME = "yolov8n.pt"
PROJECT_DIR = "runs_train_v2"
EXP_NAME = "lp_detect_v2"               

EPOCHS = 100
IMG_SIZE = 640
BATCH = 16
DEVICE = 0            
WORKERS = 4          

def main():
    if not os.path.isfile(DATA_YAML):
        raise FileNotFoundError(f"Không tìm thấy data.yaml: {DATA_YAML}")
    model = YOLO(MODEL_NAME)

    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device='cpu',
        workers=WORKERS,
        project=PROJECT_DIR,
        name=EXP_NAME,
        patience=20,         
        cache=False,          
        pretrained=True,
        verbose=True
    )

    print("\nDONE ")
    print("Kết quả lưu tại:", os.path.join(PROJECT_DIR, EXP_NAME))
    return results


if __name__ == "__main__":
    main()