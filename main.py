import cv2
import numpy as np
from tensorflow.keras.models import load_model

# 1. Load the "Brain" (Your trained model)
print("Loading model... please wait.")
model = load_model('emotion_model.h5')
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
print("Model loaded successfully!")

# 2. Setup the "Eyes" (Webcam and Face Detector)
# This loads the default face detector included in OpenCV
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0) # '0' is usually the default webcam

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Starting video feed... Press 'q' to quit.")

while True:
    # A. Read a frame from the webcam
    ret, frame = cap.read()
    if not ret:
        break
    
    # B. Convert to Grayscale (Model expects B&W)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # C. Detect Faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    # D. For every face found...
    for (x, y, w, h) in faces:
        # Draw a box around the face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Crop the face
        roi_gray = gray[y:y+h, x:x+w]
        
        # Resize to 48x48 (The size the model expects)
        roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)
        
        # Normalize (0-1) and Reshape
        if np.sum([roi_gray]) != 0:
            roi = roi_gray.astype('float') / 255.0
            roi = np.expand_dims(roi, axis=0)
            roi = np.expand_dims(roi, axis=-1) # Shape becomes (1, 48, 48, 1)

            # PREDICT!
            prediction = model.predict(roi, verbose=0)
            label = emotion_labels[prediction.argmax()]
            
            # Put text on screen
            label_position = (x, y - 10)
            cv2.putText(frame, label, label_position, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # E. Show the window
    cv2.imshow('Emotion Detector', frame)

    # F. Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()