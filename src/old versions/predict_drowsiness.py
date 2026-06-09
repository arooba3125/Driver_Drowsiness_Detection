import json
import sys

import numpy as np
import tensorflow as tf
from PIL import Image


MODEL_PATH = "models/drowsiness_mobilenet_model.h5"
LABELS_PATH = "models/class_labels.json"
IMAGE_SIZE = (224, 224)


def load_labels(labels_path):
    with open(labels_path, "r") as file:
        labels = json.load(file)
    return labels


def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMAGE_SIZE)
    image_array = np.array(image) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array


def predict_image(image_path):
    model = tf.keras.models.load_model(MODEL_PATH)
    labels = load_labels(LABELS_PATH)

    image_array = preprocess_image(image_path)

    predictions = model.predict(image_array)
    predicted_index = int(np.argmax(predictions))
    confidence = float(np.max(predictions))
    predicted_label = labels[str(predicted_index)]

    return predicted_label, confidence


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict_drowsiness.py path_to_image")
        sys.exit(1)

    image_path = sys.argv[1]
    label, confidence = predict_image(image_path)

    print("Prediction:", label)
    print("Confidence:", round(confidence, 4))
