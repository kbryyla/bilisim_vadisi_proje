from ultralytics import YOLO

model = YOLO("traffic_light/model.pt")

def detect(img):
    results = model(img)

    for r in results:
        if len(r.boxes) > 0:
            cls_id = int(r.boxes.cls[0])
            conf = float(r.boxes.conf[0])
            name = model.names[cls_id]

            return True, name, conf

    return False, None, 0.0