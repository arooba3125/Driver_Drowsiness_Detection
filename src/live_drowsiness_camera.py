import json
import time

import cv2
import numpy as np
import tensorflow as tf


MODEL_PATH = "models/drowsiness_mobilenet_model.h5"
LABELS_PATH = "models/class_labels.json"
IMAGE_SIZE = (224, 224)


def load_labels(labels_path):
    with open(labels_path, "r") as file:
        labels = json.load(file)
    return labels


def preprocess_frame(frame):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized_frame = cv2.resize(rgb_frame, IMAGE_SIZE)
    frame_array = resized_frame / 255.0
    frame_array = np.expand_dims(frame_array, axis=0)
    return frame_array


def get_risk_level(label, confidence):
    if label in ["Closed", "yawn"] and confidence >= 0.70:
        return "HIGH RISK"
    if label in ["Closed", "yawn"] and confidence >= 0.45:
        return "MEDIUM RISK"
    return "LOW RISK"


def main():
    model = tf.keras.models.load_model(MODEL_PATH)
    labels = load_labels(LABELS_PATH)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    camera = cv2.VideoCapture(0, cv2.CAP_ANY)

    if not camera.isOpened():
        print("Could not open webcam.")
        return

    print("Live camera started. Press q to quit.")

    last_prediction_time = 0
    label = "Starting..."
    confidence = 0.0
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

        face_crop = frame

        if len(faces) > 0:
            x, y, w, h = faces[0]

            x = max(0, x)
            y = max(0, y)
            x2 = min(frame.shape[1], x + w)
            y2 = min(frame.shape[0], y + h)

            face_crop = frame[y:y2, x:x2]

            cv2.rectangle(
                frame,
                (x, y),
                (x2, y2),
                (255, 255, 0),
                2
            )

        current_time = time.time()

        if current_time - last_prediction_time >= 0.5:
            input_frame = preprocess_frame(face_crop)
            predictions = model.predict(input_frame, verbose=0)

            predicted_index = int(np.argmax(predictions))
            confidence = float(np.max(predictions))
            label = labels[str(predicted_index)]
            risk = get_risk_level(label, confidence)

            last_prediction_time = current_time

        color = (0, 255, 0)

        if risk == "MEDIUM RISK":
            color = (0, 255, 255)
        elif risk == "HIGH RISK":
            color = (0, 0, 255)

        cv2.putText(
            frame,
            f"Prediction: {label} ({confidence:.2f})",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.putText(
            frame,
            f"Risk Level: {risk}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.imshow("Live Driver Drowsiness Monitor", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
