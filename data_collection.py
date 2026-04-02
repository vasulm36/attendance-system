import cv2
import random
import os

dataset_folder = input("Enter dataset (dataset/mask): ").strip()
person_name = input("Enter person name: ").strip()

person_path = f"{dataset_folder}/{person_name}"
os.makedirs(person_path, exist_ok=True)
print(f"✅ Saving to: {person_path}")

cam = cv2.VideoCapture(0)
cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

print("Press 's' to SAVE face, 'q' to QUIT")

while True:
    flag, frame = cam.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.1, 5)
    
    if flag and len(faces) > 0:
        (x, y, w, h) = faces[0]
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
    
    cv2.imshow('demo', frame)
    k = cv2.waitKey(1)
    
    if k == ord('q'):
        break
    
    if k == ord('s') and len(faces) > 0:
        roi = gray[y:y+h, x:x+w]
        roi = cv2.resize(roi, (300, 300))
        n = random.randint(1, 1000)
        filepath = f'{person_path}/{n}.jpg'
        cv2.imwrite(filepath, roi)
        print(f"✅ Saved: {filepath}")

cam.release()
cv2.destroyAllWindows()
