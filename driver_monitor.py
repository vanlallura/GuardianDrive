import cv2
import time
import numpy as np
import tensorflow as tf
import mediapipe as mp
from collections import deque

from config import *
from eye_utils import eye_aspect_ratio, LEFT_EYE_IDX, RIGHT_EYE_IDX
from mouth_utils import preprocess_mouth, get_mouth_roi
from alert import AlertSystem

# Constants
YAWN_THRESHOLD = 0.5
EAR_THRESHOLD = 0.23

# Loading models
mouth_model = tf.keras.models.load_model(YAWN_MODEL_PATH)
alert = AlertSystem(ALARM_SOUND_PATH)

# MediaPipe Face Landmarker
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path=FACE_LANDMARKER_PATH)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)
face_landmarker = vision.FaceLandmarker.create_from_options(options)

# Temporal buffers
ear_history = deque(maxlen=EAR_HISTORY)
mouth_history = deque(maxlen=MOUTH_HISTORY)

eye_closed_start = None
prev_time = time.time()
last_timestamp = -1 # To ensure monotonic timestamps

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    # Ensure timestamp always increases
    curr_timestamp = int(time.time() * 1000)
    if curr_timestamp <= last_timestamp:
        curr_timestamp = last_timestamp + 1
    last_timestamp = curr_timestamp

    result = face_landmarker.detect_for_video(mp_image, curr_timestamp)

    eye_state = "AWAKE"
    eye_color = (0, 255, 0)
    mouth_state = "NOT YAWNING"
    mouth_color = (0, 255, 0)
    head_text = "Straight face"

    if result.face_landmarks:
        landmarks = result.face_landmarks[0]
        
        # --- 1. HEAD POSE ESTIMATION (FIXED LOGIC) ---
        face_3d = []
        face_2d = []
        
        # Specific indices for PnP: Nose, Chin, Left Eye, Right Eye, Left Mouth, Right Mouth
        pnp_indices = [1, 199, 33, 263, 61, 291] 
        
        for idx in pnp_indices:
            lm = landmarks[idx]
            x, y = int(lm.x * w), int(lm.y * h)
            face_2d.append([x, y])
            face_3d.append([x, y, lm.z])

        face_2d = np.array(face_2d, dtype=np.float64)
        face_3d = np.array(face_3d, dtype=np.float64)

        # Camera Intrinsic Matrix
        focal_length = w
        center = (w/2, h/2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)

        dist_coeffs = np.zeros((4,1), dtype=np.float64)
        
        # Solve PnP
        success, rot_vec, trans_vec = cv2.solvePnP(face_3d, face_2d, camera_matrix, dist_coeffs)
        
        if success:
            rmat, _ = cv2.Rodrigues(rot_vec)
            angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

            x_angle = angles[0] * 360
            y_angle = angles[1] * 360

            if y_angle < -15 or y_angle > 15 or x_angle < -7 or x_angle > 20:
                head_text = "Not a straight face"
            else:
                head_text = "Straight face"
        
        cv2.putText(frame, head_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # --- 2. EYE ASPECT RATIO (EAR) ---
        left_eye  = [landmarks[i] for i in LEFT_EYE_IDX]
        right_eye = [landmarks[i] for i in RIGHT_EYE_IDX]
        ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0

        ear_history.append(ear)
        smooth_ear = np.mean(ear_history)

        if smooth_ear < EAR_THRESHOLD:
            eye_state, eye_color = "SLEEPY", (0, 0, 255)
        else:
            eye_state, eye_color = "AWAKE", (0, 255, 0)

        # --- 3. YAWN DETECTION ---
        mouth_roi, mouth_box = get_mouth_roi(frame, landmarks, w, h)
        mouth_input = preprocess_mouth(mouth_roi)

        if mouth_input is not None:
            pred = mouth_model.predict(mouth_input, verbose=0)[0][1]
            mouth_history.append(pred)

        smooth_mouth = np.mean(mouth_history) if mouth_history else 0
        if smooth_mouth > YAWN_THRESHOLD:
            mouth_state, mouth_color = "YAWNING", (0, 0, 255)

        # --- 4. DROWSINESS ALERT LOGIC ---
        if eye_state == "SLEEPY":
            if eye_closed_start is None:
                eye_closed_start = time.time()
            elif time.time() - eye_closed_start > CLOSED_EYE_SECONDS:
                cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 255), -1)
                cv2.putText(frame, "DRIVER DROWSINESS DETECTED", (20, 55), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
                alert.play()
        else:
            eye_closed_start = None

    # Final UI Render
    cv2.putText(frame, eye_state, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, eye_color, 2)
    cv2.putText(frame, mouth_state, (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, mouth_color, 2)

    fps = int(1 / (time.time() - prev_time))
    prev_time = time.time()
    cv2.putText(frame, f"FPS: {fps}", (w-150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Driver Drowsiness Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()