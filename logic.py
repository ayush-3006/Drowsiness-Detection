import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pygame  # <--- NEW: For Sound

# --- 1. INITIALIZE AUDIO ---
pygame.mixer.init()
try:
    # Replace "alarm.wav" with your actual filename
    alarm_sound = pygame.mixer.Sound("u_inx5oo5fv3-alarm-327234.wav.mp3") 
except:
    print("Sound file not found! Continuing without audio.")
    alarm_sound = None

# --- 2. SETUP DETECTOR ---4
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

EAR_THRESHOLD = 0.21 
CONSEC_FRAMES = 48   
COUNTER = 0
ALARM_ON = False  # Track if the alarm is currently ringing

def calculate_ear(landmarks, eye_indices):
    coords = [np.array([landmarks[i].x, landmarks[i].y]) for i in eye_indices]
    v1 = np.linalg.norm(coords[1] - coords[5])
    v2 = np.linalg.norm(coords[2] - coords[4])
    h  = np.linalg.norm(coords[0] - coords[3])
    return (v1 + v2) / (2.0 * h)

base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
options = vision.FaceLandmarkerOptions(base_options=base_options, num_faces=1)
detector = vision.FaceLandmarker.create_from_options(options)

# --- 3. MAIN LOOP ---
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success: continue

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    detection_result = detector.detect(mp_image)

    if detection_result.face_landmarks:
        for face_landmarks in detection_result.face_landmarks:
            l_ear = calculate_ear(face_landmarks, LEFT_EYE)
            r_ear = calculate_ear(face_landmarks, RIGHT_EYE)
            ear = (l_ear + r_ear) / 2.0

            if ear < EAR_THRESHOLD:
                COUNTER += 1
                if COUNTER >= CONSEC_FRAMES:
                    # FLASH SCREEN RED
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), -1)
                    frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)
                    
                    cv2.putText(frame, "DROWSINESS ALERT!", (50, frame.shape[0]//2), 
                                cv2.FONT_HERSHEY_DUPLEX, 1.5, (255, 255, 255), 3)

                    # PLAY SOUND (only if not already playing)
                    if alarm_sound and not ALARM_ON:
                        alarm_sound.play(-1) # -1 means loop forever
                        ALARM_ON = True
            else:
                COUNTER = 0
                if ALARM_ON:
                    if alarm_sound: alarm_sound.stop()
                    ALARM_ON = False

    cv2.imshow('Driver Safety System', frame)
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()