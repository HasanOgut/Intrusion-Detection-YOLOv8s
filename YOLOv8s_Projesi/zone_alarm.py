import cv2
import numpy as np
from ultralytics import YOLO

# 1. Eğitim bittiğinde oluşan EN İYİ modelin GÜNCEL yolu
MODEL_PATH = "runs/detect/train4/weights/best.pt"
model = YOLO(MODEL_PATH)

# 2. Kamera Kaynağı (0 varsayılan bilgisayar kamerasıdır)
cap = cv2.VideoCapture(0)

# 3. İhlal Bölgesinin Koordinatları (Daha küçük bir test alanı)
zone_points = np.array([
    [250, 150],  # Sol üst
    [400, 150],  # Sağ üst
    [400, 350],  # Sağ alt
    [250, 350]   # Sol alt
], np.int32)
zone_points = zone_points.reshape((-1, 1, 2))

print("Sistem devrede! Çıkmak için klavyeden 'q' tuşuna basın.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Kamera okunamadı veya bağlantı koptu.")
        break

    # Modeli çalıştır (GPU üzerinde)
    results = model.predict(frame, conf=0.5, stream=True, device="0", verbose=False)
    
    alarm_active = False

    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Kutunun köşe koordinatlarını al
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            
            # İnsanın ayaklarının olduğu referans noktasını bul (Alt Orta Nokta)
            cx = int((x1 + x2) / 2)
            cy = int(y2)
            
            # OpenCV ile bu nokta poligonun içinde mi kontrol et
            is_inside = cv2.pointPolygonTest(zone_points, (float(cx), float(cy)), False)
            
            if is_inside >= 0:
                alarm_active = True
                color = (0, 0, 255) # İçerideyse Kırmızı Kutu
            else:
                color = (0, 255, 0) # Dışarıdaysa Yeşil Kutu
                
            # Kişiyi (bounding box) ve ayak noktasını çiz
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, (cx, cy), 5, color, -1)

    # Sanal Bölgeyi (Poligonu) Ekrana Çiz
    zone_color = (0, 0, 255) if alarm_active else (255, 0, 0)
    cv2.polylines(frame, [zone_points], isClosed=True, color=zone_color, thickness=2)
    
    # Ekrana Alarm Yazısı Bas
    if alarm_active:
        cv2.putText(frame, "DIKKAT: BOLGE IHLALI!", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    cv2.imshow("Jetson Oncesi Prototip - Zone Intrusion", frame)
    
    # 'q' tuşuna basılırsa döngüyü kır ve çık
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Temizlik işlemleri
cap.release()
cv2.destroyAllWindows()
