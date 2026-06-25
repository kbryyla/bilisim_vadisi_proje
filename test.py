from ultralytics import YOLO

model = YOLO(r'C:\Users\yayla\belediye_env\runs\detect\pothole_model-5\weights\best.pt')

# Bir görsel test et
results = model(r'C:\Users\yayla\belediye_env\pothole-1\test\images', 
                conf=0.4, 
                save=True)