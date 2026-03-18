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

#Constants
YAWN_THRESHOLD = 0.5
EAR_THRESHOLD = 0.23

#Loading models
# mouth_model = tf.keras.models.load_model(MOUTH_MODEL_PATH)
mouth_model = tf.keras.models.load_model(YAWN_MODEL_PATH)
alert = AlertSystem(ALARM_SOUND_PATH)

#MediaPipe Face Landmarker
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path=FACE_LANDMARKER_PATH)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)
face_landmarker = vision.FaceLandmarker.create_from_options(options)

#Temporal buffers
ear_history = deque(maxlen=EAR_HISTORY)
mouth_history = deque(maxlen=MOUTH_HISTORY)

eye_closed_start = None
prev_time = time.time()


cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = face_landmarker.detect_for_video(
        mp_image, int(time.time() * 1000)
    )

    eye_state = "AWAKE"
    eye_color = (0, 255, 0)
    mouth_state = "NOT YAWNING"
    mouth_color = (0, 255, 0)

    # frame shape
    img_h, img_w, img_c = frame.shape
    face_3d = []
    face_2d = []

    if result.face_landmarks:
        landmarks = result.face_landmarks[0]

        # Head Pose Estimation
        for idx, lm in enumerate(landmarks):
            # eyes, the nose, the chin, and mouth
            if idx == 33 or idx == 263 or idx == 1 or idx == 61 or idx == 291 or idx == 199:

                x, y = int(lm.x*img_w),  int(lm.y*img_h)

                # get 2d & 3d coords
                face_2d.append([x,y])
                face_3d.append([x, y, lm.z])

            # converting to numpy
            face_2d = np.array(face_2d, dtype=np.float64)
            face_3d = np.array(face_3d, dtype=np.float64)

            # camera
            focal_length = img_w
            center = (img_w/2, img_h/2)
            # helps to project 3d points to 2d
            camera_matrix = np.array(
                [[focal_length, 0, center[0]],
                 [0, focal_length, center[1]],
                 [0,0,1]])
    
            dist_coeffs = np.zeros((4,1), dtype = np.float64) # Assuming no lens distortion
            
            # Perspective n point - solving for the rotation and translation that minimizes the reprojection error from 3D-2D
            (success, rotation_vector, translation_vector) = cv2.solvePnP(face_3d, face_2d, camera_matrix, dist_coeffs)
            rmat = cv2.Rodrigues(rotation_vector)[0] # rotation matrix

            # Get angles
            angles, mtxR, mtxQ, Qx, Qy, Qz = cv2.RQDecomp3x3(rmat)

            x_angle = angles[0] * 360
            y_angle = angles[1] * 360

            # See where the user's head tilting
            if y_angle < -15:
                text = "Not a straight face" #L
            elif y_angle > 15:
                text = "Not a straight face" #R
            elif x_angle < -7:
                text = "Not a straight face" #D
            elif x_angle > 20:
                text = "Not a straight face" #U
            else:
                text = "Straight face"
                print(x_angle, y_angle)

            
            # Add the text on the image
            cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        #Eyes (EAR)
        left_eye  = [landmarks[i] for i in LEFT_EYE_IDX]
        right_eye = [landmarks[i] for i in RIGHT_EYE_IDX]

        left_ear  = eye_aspect_ratio(left_eye)
        right_ear = eye_aspect_ratio(right_eye)
        ear = (left_ear + right_ear) / 2.0

        ear_history.append(ear)
        smooth_ear = np.mean(ear_history)

        eye_closed = smooth_ear < EAR_THRESHOLD

        if eye_closed:
            eye_state = "SLEEPY"
            eye_color = (0, 0, 255)
        else:
            eye_state = "AWAKE"
            eye_color = (0, 255, 0)

        #Draw eye landmarks
        for idx_list in [LEFT_EYE_IDX, RIGHT_EYE_IDX]:
            for i in idx_list:
                x = int(landmarks[i].x * w)
                y = int(landmarks[i].y * h)
                cv2.circle(frame, (x, y), 2, eye_color, -1)

        #Mouth
        mouth_roi, mouth_box = get_mouth_roi(frame, landmarks, w, h)
        # print('I am happy')   #for Debugging
        mouth_input = preprocess_mouth(mouth_roi)
        # print("Debugging",mouth_input.shape, '\n')  # Debugging line to check the shape of mouth_input

        if mouth_input is not None:
            pred = mouth_model.predict(mouth_input, verbose=0)[0][1]
            # pred = mouth_model.predict(mouth_input, verbose=0)
            # pred_indices = np.argmax(pred, axis=1)  # Get the predicted class index
            # final_pred = pred_indices[0]  # Get the confidence of the predicted class
            # mouth_history.append(final_pred)
            mouth_history.append(pred)

        smooth_mouth = np.mean(mouth_history) if mouth_history else 0
        print(f"Debugging: smooth_mouth={smooth_mouth:.4f}")  # Debugging line to check the value of smooth_mouth

        if smooth_mouth > YAWN_THRESHOLD: ###
            mouth_state = "YAWNING"
            mouth_color = (0, 0, 255)
            # alert.play()

        #Drowsiness logic
        now = time.time()
        if eye_closed:
            if eye_closed_start is None:
                eye_closed_start = now
            elif now - eye_closed_start > CLOSED_EYE_SECONDS:
                cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 255), -1)
                cv2.putText(
                    frame,
                    "DRIVER DROWSINESS DETECTED",
                    (20, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (255, 255, 255),
                    3
                )
                alert.play()
        else:
            eye_closed_start = None

        #Drawing mouth box
        if mouth_box:
            x1, y1, x2, y2 = mouth_box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

    #UI
    cv2.putText(frame, eye_state, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, eye_color, 2)

    cv2.putText(frame, mouth_state, (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, mouth_color, 2)

    fps = int(1 / (time.time() - prev_time))
    prev_time = time.time()
    cv2.putText(frame, f"FPS: {fps}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
