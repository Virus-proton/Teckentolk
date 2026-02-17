import cv2
import mediapipe as mp
import numpy as np
import time
import joblib

from PIL import Image, ImageDraw, ImageFont
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "gest_data")

os.makedirs(DATA_DIR, exist_ok=True)

# -------- MEDIA PIPE ----------
base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)
detector = vision.HandLandmarker.create_from_options(options)

# -------- KAMERA ----------
cap = cv2.VideoCapture(0)
cv2.namedWindow("Handspårning", cv2.WINDOW_NORMAL)

# -------- FONT ----------
try:
    font = ImageFont.truetype("DejaVuSans.ttf", 26)
except:
    font = ImageFont.truetype("C:/Windows/Fonts/DejaVuSans.ttf", 26)

text_output = "Tryck A, B eller C\nför att spara gest"

model = joblib.load("gesture_model.pkl")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    gesture = None

    # -------- HÄNDER ----------
    if result.hand_landmarks:
        h, w, _ = frame.shape
        for hand in result.hand_landmarks:
            gesture = []
            for lm in hand:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

                gesture.extend([lm.x, lm.y, lm.z])

        distances, neighbors = model.kneighbors([gesture], n_neighbors=1)

        if distances[0][0] < 0.5:   # <-- justera denna siffra
            pred = model.predict([gesture])[0]
            text_output = f"Jag ser: {pred}"
        else:
            text_output = "Ingen bokstav"

    else:
        text_output = ""

    # -------- TANGENTER ----------
    key = cv2.waitKey(1) & 0xFF
    if key in [ord("a"), ord("b"), ord("c"), ord("d"), ord("e"), ord("f"), ord("g"), ord("h"), ord("i"), ord("j"), ord("k"), ord("l"), ord("m"), ord("n"), ord("o"), ord("p"), ord("q"), ord("r"), ord("s"), ord("t"), ord("u"), ord("v"), ord("w"), ord("x"), ord("y"), ord("z"), ord("å"), ord("ä"), ord("ö")] and gesture is not None:
        label = chr(key).upper()
        filename = os.path.join(DATA_DIR, f"data_{label}_{int(time.time())}.npy")
        np.save(filename, np.array(gesture))
        text_output = f"Sparade gest: {label}"

    # -------- TEXTPANEL ----------
    panel_width = 320
    panel = 255 * np.ones((frame.shape[0], panel_width, 3), dtype=np.uint8)

    panel_pil = Image.fromarray(panel)
    draw = ImageDraw.Draw(panel_pil)

    draw.text((20, 20), "TEXT", font=font, fill=(0, 0, 0))

    y = 80
    for line in text_output.split("\n"):
        draw.text((20, y), line, font=font, fill=(0, 0, 0))
        y += 32

    panel = np.array(panel_pil)

    combined = np.hstack((frame, panel))
    cv2.imshow("Handspårning", combined)

    if key == ord(" "):
        break

cap.release()
cv2.destroyAllWindows()
