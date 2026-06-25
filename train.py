from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('yolov8n.pt')

    model.train(
        data=r'C:\Users\yayla\belediye_env\pothole-1\data.yaml',
        epochs=50,
        imgsz=640,
        batch=4,
        name='pothole_model',
        device=0,
        workers=0  # Windows için bunu ekle
    )