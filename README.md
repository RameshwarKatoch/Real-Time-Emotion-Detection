# Real-Time Emotion Detection (DeepFace)

A robust real-time facial emotion recognition system built using **Python**, **OpenCV**, and the **DeepFace** library. This project utilizes pre-trained state-of-the-art Deep Learning models to analyze facial expressions from a live webcam feed.

## 🚀 Features
- **Real-Time Detection:** Captures video feed using OpenCV.
- **Deep Learning Integration:** Uses `DeepFace` (Facebook's Deep Learning library) for high-accuracy emotion analysis.
- **Performance Optimization:** Implements frame-skipping logic (analyzing every 5th frame) to ensure smooth video playback without lag.
- **Robustness:** Handles face detection failures gracefully without crashing.

## 🛠️ Tech Stack
- **Language:** Python
- **Computer Vision:** OpenCV (`cv2`)
- **Deep Learning:** DeepFace (`deepface`), TensorFlow/Keras

## ⚙️ How It Works
1.  **Face Detection:** Uses Haar Cascades to locate faces in the video frame.
2.  **ROI Extraction:** Crops the face region of interest (ROI).
3.  **Inference:** Feeds the ROI into the DeepFace analyzer to predict the dominant emotion (Happy, Sad, Neutral, Angry, etc.).
4.  **Visualization:** Overlays the predicted emotion label and a bounding box on the live video feed.

## 📦 Usage
1.  Clone the repository.
2.  Install dependencies:
    ```bash
    pip install deepface tf-keras opencv-python
    ```
3.  Run the script:
    ```bash
    python deepface_main.py
    ```
