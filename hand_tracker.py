import cv2
import mediapipe as mp
import numpy as np
import time
import os
import tensorflow as tf

# ==========================================================
# PRESTANDAINSTÄLLNINGAR
# ==========================================================

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

PREDICT_EVERY_N_FRAMES = 4
DETECT_EVERY_N_FRAMES = 2

confidence_threshold = 0.75

same_letter_cooldown = 2.0
new_letter_cooldown = 1.0
save_cooldown = 0.15

# ==========================================================
# GLOBALA VARIABLER
# ==========================================================

written_text = ""
last_added_letter = None
last_write_time = 0
last_save_time = 0
write_mode = True

frame_counter = 0
last_result = None
last_pred_letter = None

letters = list("ABCDEFGHIJKLMNOPQRSTUVWXYZÅÄÖ")

# ==========================================================
# DATAFOLDER
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "gest_data")
os.makedirs(DATA_DIR, exist_ok=True)

# ==========================================================
# MEDIA PIPE (OPTIMERAD)
# ==========================================================

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = vision.HandLandmarker.create_from_options(options)

# ==========================================================
# KAMERA
# ==========================================================

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

cv2.namedWindow("Handspårning", cv2.WINDOW_NORMAL)

# ==========================================================
# MODELL (INFERENCE OPTIMERAD)
# ==========================================================

model = tf.keras.models.load_model("gesture_model.keras", compile=False)
model.trainable = False

# ==========================================================
# HAND CONNECTIONS
# ==========================================================

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20)
]

# ==========================================================
# FUNKTIONER
# ==========================================================

def clear_text():
    global written_text, last_added_letter, last_write_time
    written_text = ""
    last_added_letter = None
    last_write_time = time.time()

def save_gesture(label, gesture):
    letter_dir = os.path.join(DATA_DIR, label.upper())
    os.makedirs(letter_dir, exist_ok=True)
    filename = os.path.join(letter_dir, f"data_{label}_{int(time.time())}.npy")
    np.save(filename, np.asarray(gesture, dtype=np.float32))

# ==========================================================
# HUVUDLOOP
# ==========================================================

while True:
    ret, frame = cap.read()
    if not ret:
        break

    start_time = time.time()
    frame_counter += 1

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # ======================================================
    # MEDIA PIPE (kör inte varje frame)
    # ======================================================

    if frame_counter % DETECT_EVERY_N_FRAMES == 0:
        try:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            last_result = detector.detect(mp_image)
        except:
            last_result = None

    result = last_result

    gesture = None
    hand_visible = False

    # ======================================================
    # HAND LANDMARKS
    # ======================================================

    if result and result.hand_landmarks:
        hand_visible = True
        h, w, _ = frame.shape

        hand = result.hand_landmarks[0]
        gesture = np.zeros(63, dtype=np.float32)

        for i, lm in enumerate(hand):
            cx, cy = int(lm.x * w), int(lm.y * h)
            gesture[i*3:i*3+3] = [lm.x, lm.y, lm.z]

            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

        for start_idx, end_idx in HAND_CONNECTIONS:
            p1 = (int(hand[start_idx].x * w), int(hand[start_idx].y * h))
            p2 = (int(hand[end_idx].x * w), int(hand[end_idx].y * h))
            cv2.line(frame, p1, p2, (255,255,255), 1)

    # ======================================================
    # TENSORFLOW (kör inte varje frame)
    # ======================================================

    pred_letter = None
    current_time = time.time()

    if hand_visible and gesture is not None:
        if frame_counter % PREDICT_EVERY_N_FRAMES == 0:

            gesture_array = gesture.reshape(1, -1)
            preds = model(gesture_array, training=False).numpy()[0]

            pred_index = np.argmax(preds)
            confidence = preds[pred_index]

            if confidence > confidence_threshold:
                last_pred_letter = letters[pred_index]
            else:
                last_pred_letter = None

        pred_letter = last_pred_letter

        # ==============================================
        # SKRIVLOGIK
        # ==============================================

        if write_mode and pred_letter is not None:

            if pred_letter == last_added_letter:
                if current_time - last_write_time > same_letter_cooldown:
                    written_text += pred_letter
                    last_write_time = current_time
            else:
                if current_time - last_write_time > new_letter_cooldown:
                    written_text += pred_letter
                    last_added_letter = pred_letter
                    last_write_time = current_time

    else:
        last_added_letter = None

    # ======================================================
    # TANGENTER
    # ======================================================

    key = cv2.waitKey(1) & 0xFF

    if key in list(range(97, 123)) + [229, 228, 246]:
        if gesture is not None and (current_time - last_save_time > save_cooldown):
            label = chr(key).upper()
            save_gesture(label, gesture)
            last_save_time = current_time

    if key == 8:
        clear_text()

    if key == 13:
        write_mode = not write_mode

    if key == 27:
        break

    # ======================================================
    # TEXTPANEL (OpenCV istället för PIL)
    # ======================================================

    panel_width = 300
    panel = np.ones((frame.shape[0], panel_width, 3), dtype=np.uint8) * 255

    cv2.putText(panel, "TEXT", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0,0,0), 2)

    y = 80

    if write_mode:
        lines = written_text.split("\n")
    else:
        lines = [f"Jag ser: {pred_letter}" if pred_letter else ""]

    for line in lines:
        cv2.putText(panel, line, (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0,0,0), 2)
        y += 30

    # FPS DISPLAY
    fps = 1 / (time.time() - start_time)
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0,255,0), 2)

    combined = np.hstack((frame, panel))
    cv2.imshow("Handspårning", combined)

# ==========================================================
# STÄNG
# ==========================================================

cap.release()
cv2.destroyAllWindows()