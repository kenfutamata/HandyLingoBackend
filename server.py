from fastapi import FastAPI, UploadFile, File, Form
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from typing import List
import uvicorn
import os

app = FastAPI()

# 1. Load model
model = tf.keras.models.load_model('model/sign_language_model.h5')
mp_holistic = mp.solutions.holistic.Holistic(
    static_image_mode=False,
    min_detection_confidence=0.5,  # Increased confidence for better tracking
    min_tracking_confidence=0.5
)

label_map = ["(none)", "hello", "i_love_you", "no", "okay", "please", "thank_you", "yes"]

fsl_map = {
    "hello": "HELLO",
    "thank_you": "SALAMAT",
    "i_love_you": "MAHAL KITA",
    "please": "PAKIUSAP",
    "yes": "OO",
    "no": "HINDI",
    "okay": "MAAYOS",
}


def extract_keypoints(results):
    lh = np.array([[lm.x, lm.y, lm.z] for lm in
                   results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21 * 3)
    rh = np.array([[lm.x, lm.y, lm.z] for lm in
                   results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(
        21 * 3)
    pose = np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in
                     results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33 * 4)
    return np.concatenate([lh, rh, pose])


@app.post("/predict")
async def predict(
        files: List[UploadFile] = File(...),
        language: str = Form("asl")
):
    raw_sequence = []
    for file in files:
        bytes_data = await file.read()
        nparr = np.frombuffer(bytes_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None: continue

        # IMPORTANT: Check if your training data was flipped.
        # If "no" is becoming "yes", try commenting out the flip line below.
        frame = cv2.flip(frame, 1)

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = mp_holistic.process(img_rgb)
        raw_sequence.append(extract_keypoints(res))

    if len(raw_sequence) < 5:  # Increased minimum frames for accuracy
        return {"prediction_label": "(none)", "confidence": 0}

    indices = np.linspace(0, len(raw_sequence) - 1, 30)
    final_sequence = [raw_sequence[int(i)] for i in indices]

    input_data = np.expand_dims(final_sequence, axis=0)
    prediction = model.predict(input_data, verbose=0)[0]
    res_index = np.argmax(prediction)

    confidence = float(prediction[res_index])

    # --- CONFIDENCE THRESHOLD LOGIC ---
    # Change 0.7 to 0.8 if it's still guessing wrong.
    threshold = 0.7

    if confidence < threshold:
        detected_word = "(none)"
        print(f"Low Confidence ({confidence:.2f}). Predicted {label_map[res_index]} but rejected.")
    else:
        detected_word = label_map[res_index]

    if language == "fsl" and detected_word != "(none)":
        final_label = fsl_map.get(detected_word, detected_word.upper())
    else:
        final_label = detected_word.upper()

    print(f"Context: {language.upper()} -> Result: {final_label} ({confidence:.2f})")

    return {
        "prediction_label": final_label,
        "confidence": confidence
    }


if __name__ == "__main__":
    # Get the port from the environment variable (Render/Railway sets this)
    port = int(os.environ.get("PORT", 8001))
    # Use 0.0.0.0 to allow external connections
    uvicorn.run(app, host="0.0.0.0", port=port)