import cv2
import csv
import os
from datetime import datetime
import numpy as np

# FIX Qt spam
os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["CV_QUIET"] = "1"

print("🔄 Loading model...")
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read('trainingData.yml')

# FIXED: UNIQUE NAMES ONLY
names = {}
label_id = 0
for base_dir in ['dataset', 'mask']:
    if os.path.exists(base_dir):
        for person in os.listdir(base_dir):
            person_path = os.path.join(base_dir, person)
            if os.path.isdir(person_path) and person not in names.values():
                names[label_id] = person
                label_id += 1

print(f"👥 UNIQUE Students ({len(names)}): {list(names.values())}")

# CSV
date_str = datetime.now().strftime("%Y-%m-%d")
csv_file = f"attendance_{date_str}.csv"
if not os.path.exists(csv_file):
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Name', 'Time', 'Status'])

today_attendance = set()

# MASSIVE CAMERA + FULLSCREEN DISPLAY
cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
cam = cv2.VideoCapture(0)

# FORCE HIGH RES [web:302]
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cam.set(cv2.CAP_PROP_FPS, 30)
cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# FULLSCREEN WINDOW
cv2.namedWindow('🎓 ATTENDANCE SYSTEM', cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty('🎓 ATTENDANCE SYSTEM', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

print(f"📊 Saving: {csv_file}")
print("🎥 FULLSCREEN - SHOW YOUR FACE!")

while True:
    ret, frame = cam.read()
    if not ret: 
        print("❌ Camera error")
        break
    
    # RESIZE TO FULLSCREEN (1920x1080)
    display_frame = cv2.resize(frame, (1920, 1080))
    height, width = frame.shape[:2]
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.1, 4)
    
    for (x, y, w, h) in faces:
        # Scale to display coords
        disp_x, disp_y, disp_w, disp_h = int(x*1920/width), int(y*1080/height), int(w*1920/width), int(h*1080/height)
        
        roi = cv2.resize(gray[y:y+h, x:x+w], (100, 100))
        id_, conf = recognizer.predict(roi)
        
        if id_ in names and conf < 85:
            name = names[id_]
            confidence = f"{100-conf:.1f}%"
            
            # MARK ATTENDANCE (ONCE)
            if name not in today_attendance:
                today_attendance.add(name)
                time_now = datetime.now().strftime("%H:%M:%S")
                with open(csv_file, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([name, time_now, "PRESENT"])
                print(f"✅ {name} ({confidence}) MARKED! {time_now}")
            
            # GIANT GREEN BOX + TEXT
            cv2.rectangle(display_frame, (disp_x, disp_y), (disp_x+disp_w, disp_y+disp_h), (0, 255, 0), 5)
            cv2.rectangle(display_frame, (disp_x-2, disp_y-45), (disp_x+disp_w+2, disp_y+5), (0, 255, 0), -1)
            cv2.putText(display_frame, f'{name} - PRESENT', (disp_x, disp_y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 4)
            cv2.putText(display_frame, f'{confidence} confidence', (disp_x, disp_y+35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        else:
            # RED UNKNOWN BOX
            cv2.rectangle(display_frame, (disp_x, disp_y), (disp_x+disp_w, disp_y+disp_h), (0, 0, 255), 4)
            cv2.putText(display_frame, f'UNKNOWN (ID:{id_})', (disp_x, disp_y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    
    # GIANT STATUS BAR
    cv2.rectangle(display_frame, (10, 10), (650, 80), (50, 50, 50), -1)
    status = f"TODAY: {len(today_attendance)}/{len(names)} | Q=Quit | CSV: {csv_file}"
    cv2.putText(display_frame, status, (25, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    
    cv2.imshow('🎓 ATTENDANCE SYSTEM', display_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
print(f"🎉 FINISHED! {len(today_attendance)} students → {csv_file}")
