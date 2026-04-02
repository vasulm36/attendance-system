import cv2
import numpy as np
import os
import pickle

# Load trained model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read('trainingData.yml')
                    
# Create names dictionary from folders
names = {}
base_dirs = ['dataset', 'mask']
id_counter = 0

for base_dir in base_dirs:
    if os.path.exists(base_dir):
        for person_folder in os.listdir(base_dir):
            person_path = os.path.join(base_dir, person_folder)
            if os.path.isdir(person_path):
                names[id_counter] = person_folder
                id_counter += 1

print("📋 Names loaded:", names)

cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
cam = cv2.VideoCapture(0)

while True:
    ret, frame = cam.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.1, 5)
    
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # Recognize
        id_, conf = recognizer.predict(roi_gray)
        if id_ in names:
            name = names[id_]
            confidence_text = f'{conf:.2f}%'
            cv2.putText(frame, f'{name}: {confidence_text}', (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        else:
            cv2.putText(frame, f'Unknown ID: {id_}', (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    
    cv2.imshow('Live Recognition', frame)
    k = cv2.waitKey(1)
    if k == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
