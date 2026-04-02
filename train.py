import cv2
import numpy as np
import os

# Load cascade
cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

faces = []
labels = []

# Scan BOTH dataset and mask folders
base_dirs = ['dataset', 'mask']
label_id = 0
name_to_id = {}

print("🔍 Scanning training data...")
for base_dir in base_dirs:
    if not os.path.exists(base_dir):
        continue
    for person in os.listdir(base_dir):
        person_path = f"{base_dir}/{person}"
        if os.path.isdir(person_path):
            name_to_id[label_id] = person
            print(f"  📁 {person_path}")
            
            for img_name in os.listdir(person_path):
                if img_name.endswith('.jpg'):
                    img_path = f"{person_path}/{img_name}"
                    img = cv2.imread(img_path, 0)
                    if img is not None:
                        face = cascade.detectMultiScale(img, 1.1, 5)
                        if len(face) > 0:
                            faces.append(img)
                            labels.append(label_id)
            label_id += 1

print(f"✅ {len(faces)} faces collected from {len(set(labels))} people")

# Train recognizer
if len(faces) > 0:
    recog = cv2.face.LBPHFaceRecognizer_create()
    recog.train(faces, np.array(labels))
    recog.save('trainingData.yml')
    print("✅ Model saved: trainingData.yml")
else:
    print("❌ No faces found! Collect more images.")
