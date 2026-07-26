import cv2
from ultralytics import YOLO
import easyocr
from datetime import datetime
import os
import re

# 1. إعداد الموديلات (YOLOv8 & EasyOCR)
# استخدام نموذج YOLOv8 المصغر للكشف السريع
model = YOLO('yolov8n.pt') 
reader = easyocr.Reader(['en'])

# 2. إعدادات الفيديو وملف حفظ النتائج
video_path = 'carr.mp4'  # مسار فيديو السيارات
cap = cv2.VideoCapture(video_path)
csv_file = 'traffic_results.csv'

# إنشاء ملف CSV إذا لم يكن موجوداً
if not os.path.exists(csv_file):
    with open(csv_file, 'w') as f:
        f.write("Time,Plate_Number,City\n")

total_cars = 0
frame_count = 0

# 3. دالة مطابقة أرقام اللوحات مع المحافظات العراقية
def get_iraq_city(text):
    numbers = re.findall(r'\d+', text)
    if not numbers: 
        return 'Iraq'
    
    full_num = "".join(numbers)
    
    # الرموز الرسمية للمحافظات العراقية
    if '11' in full_num or '21' in full_num: return 'Baghdad'
    if '22' in full_num: return 'Erbil'
    if '24' in full_num: return 'Duhok'
    if '23' in full_num: return 'Sulaymaniyah'
    if '25' in full_num: return 'Kirkuk'
    if '27' in full_num: return 'Ninawa'
    if '31' in full_num: return 'Basra'
    if '35' in full_num: return 'Najaf'
    if '36' in full_num: return 'Karbala'
    if '33' in full_num: return 'Babil'
    
    return 'Iraq'

# --- بداية معالجة الفيديو ---
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: 
        break

    # تسريع المعالجة بعبور بعض الإطارات (Processing Every 3rd Frame)
    frame_count += 1
    if frame_count % 3 != 0: 
        continue

    # كشف الأجسام باستخدام YOLOv8
    results = model.predict(frame, conf=0.25, imgsz=640, verbose=False)

    for result in results:
        for box in result.boxes:
            cls = int(box.cls[0])
            
            # الصنف رقم 2 في COCO Dataset يمثل السيارات (Car)
            if cls == 2: 
                total_cars += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # أ- رسم المربع الأخضر الكبير على جسم السيارة
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # ب- قص منطقة السيارة للتركيز عليها (Cropping)
                car_img = frame[y1:y2, x1:x2]
                
                try:
                    # ج- قراءة النص داخل صورة السيارة باستخدام EasyOCR
                    ocr_results = reader.readtext(car_img)
                    
                    for (bbox, text, prob) in ocr_results:
                        if prob > 0.3: # نسبة ثقة القراءة
                            
                            # تحويل إحداثيات اللوحة إلى إحداثيات الشاشة الكاملة
                            (tl, tr, br, bl) = bbox
                            px1, py1 = int(tl[0] + x1), int(tl[1] + y1)
                            px2, py2 = int(br[0] + x1), int(br[1] + y1)
                            
                            # د- رسم المربع الأزرق الصغير على نص اللوحة
                            cv2.rectangle(frame, (px1, py1), (px2, py2), (255, 0, 0), 2) 
                            
                            # هـ- استخراج اسم المحافظة وتجهيز النص النهائي
                            city_name = get_iraq_city(text)
                            current_time = datetime.now().strftime("%H:%M:%S")
                            
                            label = f"{text} | {city_name}"
                            
                            # و- طباعة النص والمحافظة فوق السيارة
                            cv2.putText(frame, label, (x1, y1 - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                            
                            # ز- حفظ النتيجة تلقائياً في ملف Excel/CSV
                            with open(csv_file, 'a') as f:
                                f.write(f"{current_time},{text},{city_name}\n")
                except:
                    continue

    # 4. عرض واجهة العداد في أعلى الشاشة
    cv2.rectangle(frame, (10, 10), (300, 70), (0, 0, 0), -1)
    cv2.putText(frame, f"Cars: {total_cars}", (20, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # عرض الفيديو النهائي
    cv2.imshow('Smart Traffic System', frame)
    
    # الإغلاق عند الضغط على حرف 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'): 
        break

cap.release()
cv2.destroyAllWindows()
      
