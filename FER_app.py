import multiprocessing
import numpy as np
import cv2
import sys
import time
import os

# --- Configurations ---
MODEL_PATH = 'FER_model.h5'
EMOTION_LABELS = {
    0: 'Angry', 
    1: 'Disgust', 
    2: 'Fear', 
    3: 'Happy', 
    4: 'Sad', 
    5: 'Surprise', 
    6: 'Neutral'
}

def predictor_process(input_queue, output_queue, model_path):
    """
    Process that handles TensorFlow model loading and prediction.
    Isolating this avoids Segfaults with OpenCV.
    """
    try:
        # Import TensorFlow ONLY inside this process
        import tensorflow as tf
        from tensorflow.keras.models import load_model
        
        # Configure CPU/GPU visibility if needed (Optional: hide GPU if causing issues)
        # os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

        print("[Predictor] Loading TensorFlow model...")
        model = load_model(model_path)
        print("[Predictor] Model loaded successfully.")
        
        # Signal ready
        output_queue.put("READY")
        
        while True:
            item = input_queue.get()
            if item is None:
                break # Exit signal
            
            face_id, roi_pixels = item
            
            # Preprocess
            # roi_pixels is (48, 48)
            roi = roi_pixels.astype('float32') / 255.0
            roi = np.expand_dims(roi, axis=0) # (1, 48, 48)
            roi = np.expand_dims(roi, axis=-1) # (1, 48, 48, 1) if grayscale passed
            
            # Predict
            preds = model.predict(roi, verbose=0)[0]
            label_index = np.argmax(preds)
            confidence = preds[label_index]
            
            output_queue.put((face_id, label_index, confidence))
            
    except Exception as e:
        print(f"[Predictor] Error: {e}")
        output_queue.put("ERROR")

def main():
    # Use 'spawn' to ensure clean process memory (critical for library isolation)
    multiprocessing.set_start_method('spawn', force=True)
    
    input_queue = multiprocessing.Queue()
    output_queue = multiprocessing.Queue()
    
    print("[Main] Starting predictor process...")
    p = multiprocessing.Process(target=predictor_process, args=(input_queue, output_queue, MODEL_PATH))
    p.start()
    
    # Wait for ready
    status = output_queue.get()
    if status != "READY":
        print("[Main] Predictor failed to start.")
        p.terminate()
        return

    print("[Main] Predictor ready.")
    
    # Initialize OpenCV
    print("[Main] Starting Webcam...")
    face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("[Main] Error: No webcam found.")
        input_queue.put(None)
        p.join()
        return

    print("[Main] Webcam started. Press 'q' to quit.")
    
    frame_count = 0 
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_classifier.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
            
            # For each face, send to predictor
            # To avoid lag, we might want to skip frames or only predict every N frames
            # But let's try synchronous first for stability
            
            predictions = []
            
            for i, (x, y, w, h) in enumerate(faces):
                roi_gray = gray[y:y+h, x:x+w]
                roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)
                
                # Send to worker
                input_queue.put((i, roi_gray))
                
                # Wait for result (Synchronous blocking)
                # In production, this should be async, but for this task syncing is safer against race conditions
                res = output_queue.get()
                if res == "ERROR":
                    print("Predictor crashed.")
                    break
                
                predictions.append((i, res, (x,y,w,h)))

            # Draw results
            for (face_id, res_data, box) in predictions:
                _, label_idx, conf = res_data
                x, y, w, h = box
                
                label = EMOTION_LABELS.get(label_idx, 'Unknown')
                text = f"{label} ({conf*100:.1f}%)"
                
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 20, 55), 2)
                cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

            cv2.imshow('Real-time Emotion Recognition (Multiprocess)', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("[Main] Interrupted.")
    finally:
        print("[Main] Cleaning up...")
        input_queue.put(None)
        p.join()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
