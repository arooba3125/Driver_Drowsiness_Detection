import json
import time

import cv2
import numpy as np
import tensorflow as tf


MODEL_PATH = "models/improved_eye_state_model.h5"
LABELS_PATH = "models/improved_eye_class_labels.json"

IMAGE_SIZE = (224, 224)

BLINK_MIN_MS = 100
BLINK_MAX_MS = 400
DROWSY_MS = 800


def load_labels(labels_path):
    with open(labels_path, "r") as file:
        labels = json.load(file)
    return labels


def preprocess_crop(crop):
    rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    resized_crop = cv2.resize(rgb_crop, IMAGE_SIZE)
    crop_array = resized_crop / 255.0
    crop_array = np.expand_dims(crop_array, axis=0)
    return crop_array


def normalize_eye_crop(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def main():
    model = tf.keras.models.load_model(MODEL_PATH)
    labels = load_labels(LABELS_PATH)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye.xml"
    )

    camera = cv2.VideoCapture(0, cv2.CAP_ANY)
    if not camera.isOpened():
        print("Could not open webcam.")
        return

    print("Live eye monitor started. Press q to quit.")

    last_prediction_time = 0.0
    label = "Starting..."
    confidence = 0.0

    closed_start_time = None
    closed_duration_ms = 0
    blink_count = 0
    eye_state_text = "Checking"
    risk = "LOW RISK"

    while True:
        ret, frame = camera.read()
        if not ret:
            print("Could not read frame.")
            break

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray_frame,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80)
        )

        eye_crops = []

        if len(faces) > 0:
            x, y, w, h = faces[0]
            face_gray = gray_frame[y:y + h, x:x + w]
            face_color = frame[y:y + h, x:x + w]

            eyes = eye_cascade.detectMultiScale(
                face_gray,
                scaleFactor=1.1,
                minNeighbors=8,
                minSize=(25, 25)
            )

            for ex, ey, ew, eh in eyes[:2]:
                crop = face_color[ey:ey + eh, ex:ex + ew]
                if crop.size > 0:
                    eye_crops.append(normalize_eye_crop(crop))

                cv2.rectangle(
                    frame,
                    (x + ex, y + ey),
                    (x + ex + ew, y + ey + eh),
                    (255, 255, 0),
                    2
                )

        current_time = time.time()

        if len(eye_crops) > 0 and current_time - last_prediction_time >= 0.20:
            probs = []
            for crop in eye_crops:
                input_eye = preprocess_crop(crop)
                pred = model.predict(input_eye, verbose=0)[0]
                probs.append(pred)

            avg_pred = np.mean(np.array(probs), axis=0)
            predicted_index = int(np.argmax(avg_pred))
            confidence = float(np.max(avg_pred))
            label = labels[str(predicted_index)]
            last_prediction_time = current_time

        # Blink vs drowsiness logic
        is_closed = (label == "Closed" and confidence >= 0.70)

        if is_closed:
            if closed_start_time is None:
                closed_start_time = current_time
            closed_duration_ms = int((current_time - closed_start_time) * 1000)

            if closed_duration_ms >= DROWSY_MS:
                eye_state_text = "Drowsy (long eye closure)"
                risk = "HIGH RISK"
            else:
                eye_state_text = "Blink/Checking"
                risk = "LOW RISK"
        else:
            if closed_start_time is not None:
                total_closed_ms = int((current_time - closed_start_time) * 1000)
                if BLINK_MIN_MS <= total_closed_ms <= BLINK_MAX_MS:
                    blink_count += 1

            closed_start_time = None
            closed_duration_ms = 0
            eye_state_text = "Open"
            risk = "LOW RISK"

        color = (0, 255, 0)
        if risk == "HIGH RISK":
            color = (0, 0, 255)

        cv2.putText(
            frame,
            f"Eye Label: {label} ({confidence:.2f})",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            color,
            2
        )
        cv2.putText(
            frame,
            f"Eye State: {eye_state_text}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            color,
            2
        )
        cv2.putText(
            frame,
            f"Closed Duration: {closed_duration_ms} ms",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            color,
            2
        )
        cv2.putText(
            frame,
            f"Blink Count: {blink_count}",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2
        )
        cv2.putText(
            frame,
            f"Risk Level: {risk}",
            (20, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            color,
            2
        )

        cv2.imshow("Live Eye State Monitor", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()