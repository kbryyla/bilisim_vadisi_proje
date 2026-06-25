from flask import Flask, request, jsonify
from ultralytics import YOLO
import base64
import cv2
import numpy as np
from pyngrok import ngrok
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from dotenv import load_dotenv
import os

load_dotenv()


password = os.getenv("password")

app = Flask(__name__)
model = YOLO(r'C:\Users\yayla\belediye_env\runs\detect\pothole_model-5\weights\best.pt')
@app.route('/detect', methods=['POST'])
def detect():
   
    file = request.files['image']
    konum = request.form.get('konum', 'Konum bilinmiyor')
    
    img_array = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    
    results = model(img, conf=0.4)
    
    result_img = results[0].plot()
    _, buffer = cv2.imencode('.jpg', result_img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    
    detections = []
    for box in results[0].boxes:
        detections.append({
            'class': results[0].names[int(box.cls)],
            'confidence': float(box.conf)
        })
    
    # Tespit varsa email gönder
    if detections:
        email_gonder(konum, detections)
    
    return jsonify({
        'image': img_base64,
        'detections': detections
    })


GMAIL_USER = 'yaylakubra144@gmail.com'      # kendi gmail'in
GMAIL_PASSWORD = password  # 16 haneli app password
ALICI_EMAIL = 'yyl1kbr@gmail.com'   # gönderilecek email

def email_gonder(konum, tespitler):
    msg = MIMEMultipart()
    msg['From'] = GMAIL_USER
    msg['To'] = ALICI_EMAIL
    msg['Subject'] = 'Yeni Çukur Tespiti!'

    icerik = f"""
    Cukur tespit edildi!
    
    Konum: {konum} 
    
    Lutfen ilgili ekibi yonlendirin.
    """
    msg.attach(MIMEText(icerik, 'plain'))

    with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
        server.local_hostname = 'localhost'  # bunu ekle
        server.login(GMAIL_USER, GMAIL_PASSWORD)
        server.sendmail(GMAIL_USER, ALICI_EMAIL, msg.as_string())



if __name__ == '__main__':
    public_url = ngrok.connect(5000)
    print(f"Public URL: {public_url}")
    app.run(host='0.0.0.0', port=5000, debug=False)