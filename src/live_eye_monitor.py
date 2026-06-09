# Import json to load eye class label index-to-name mapping from disk
import json
# Import time for measuring eye-closure duration in milliseconds and throttling inference rate
import time

# Import OpenCV for webcam, Haar cascades, image preprocessing, and HUD overlays
import cv2
# Import NumPy for batching/averaging eye predictions across both eyes
import numpy as np
# Import TensorFlow/Keras to load and run the trained eye open/closed classifier
import tensorflow as tf


# Path to the saved Keras eye-state model (Open vs Closed)
MODEL_PATH = "models/improved_eye_state_model.h5"
# Path to JSON mapping from class index strings ("0", "1") to label names
LABELS_PATH = "models/improved_eye_class_labels.json"

# Input spatial size expected by the eye CNN (must match training preprocessing)
IMAGE_SIZE = (224, 224)

# Minimum closed-eye duration (ms) to count as a blink rather than noise
BLINK_MIN_MS = 100
# Maximum closed-eye duration (ms) still classified as a blink (not drowsiness)
BLINK_MAX_MS = 400
# Closed-eye duration (ms) at or above this threshold triggers HIGH RISK drowsiness alert
DROWSY_MS = 800


# Load class labels from JSON file produced during eye model training
def load_labels(labels_path):
    # Open labels file for reading
    with open(labels_path, "r") as file:
        # Parse JSON object mapping index strings to "Open"/"Closed" etc.
        labels = json.load(file)
    # Return dict used to decode argmax index from model output
    return labels


# Convert a BGR eye crop into a normalized batch-of-one tensor for the Keras model
def preprocess_crop(crop):
    # Model was trained on RGB; OpenCV loads webcam frames as BGR
    rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    # Resize to fixed IMAGE_SIZE required by the network input layer
    resized_crop = cv2.resize(rgb_crop, IMAGE_SIZE)
    # Scale pixel values from [0,255] to [0,1] as in training
    crop_array = resized_crop / 255.0
    # Add batch dimension: shape (1, H, W, 3) for model.predict
    crop_array = np.expand_dims(crop_array, axis=0)
    # Return batch-of-one float tensor ready for model.predict
    return crop_array


# Improve eye crop contrast via histogram equalization on grayscale before CNN inference
def normalize_eye_crop(crop):
    # Convert to single-channel grayscale
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Equalize histogram to reduce lighting variance across drivers/environments
    gray = cv2.equalizeHist(gray)
    # Convert back to 3-channel BGR so preprocess_crop's RGB path still works
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# Main live loop: detect face/eyes, classify eye state, distinguish blink vs drowsiness
def main():
    # Load trained eye-state Keras model from disk
    model = tf.keras.models.load_model(MODEL_PATH)
    # Load index-to-label mapping for decoding predictions
    labels = load_labels(LABELS_PATH)

    # Haar cascade for locating faces in each frame
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"  # Standard frontal face Haar XML
    )
    # Haar cascade for locating eyes within the face ROI
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye.xml"  # Standard eye Haar XML
    )

    # Open default webcam
    camera = cv2.VideoCapture(0, cv2.CAP_ANY)
    # Verify camera opened successfully
    if not camera.isOpened():
        print("Could not open webcam.")
        return

    print("Live eye monitor started. Press q to quit.")

    # Timestamp of last CNN inference — used to limit predict rate (~5 Hz)
    last_prediction_time = 0.0
    # Latest predicted eye label shown on HUD until next inference
    label = "Starting..."
    # Confidence of latest prediction (max softmax probability)
    confidence = 0.0

    # Unix time when current eye-closure episode began (None when eyes open)
    closed_start_time = None
    # Duration in ms of ongoing closure (updated each frame while closed)
    closed_duration_ms = 0
    # Count of blinks detected (closure between BLINK_MIN_MS and BLINK_MAX_MS)
    blink_count = 0
    # Human-readable state: Open, Blink/Checking, or Drowsy
    eye_state_text = "Checking"
    # Risk tier derived from closure duration logic
    risk = "LOW RISK"

    # Process frames until user presses 'q' or read fails
    while True:
        # Capture one frame from webcam
        ret, frame = camera.read()
        # Exit if capture failed
        if not ret:
            print("Could not read frame.")
            break

        # Grayscale copy of frame for Haar cascade detectors
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces in full frame
        faces = face_cascade.detectMultiScale(
            gray_frame,  # Grayscale full frame
            scaleFactor=1.1,  # Pyramid scale step between window sizes
            minNeighbors=5,  # Detections need 5 neighbor overlaps to survive
            minSize=(80, 80)  # Ignore face candidates smaller than 80×80
        )

        # List of normalized eye crops to classify (up to two eyes)
        eye_crops = []

        # If at least one face found, process the first (single-driver assumption)
        if len(faces) > 0:
            # Face bounding box coordinates
            x, y, w, h = faces[0]
            # Grayscale ROI of face for eye cascade
            face_gray = gray_frame[y:y + h, x:x + w]
            # Color ROI of face for extracting eye pixel crops
            face_color = frame[y:y + h, x:x + w]

            # Detect eyes inside face ROI
            eyes = eye_cascade.detectMultiScale(
                face_gray,  # Grayscale face ROI only
                scaleFactor=1.1,  # Same pyramid step as face detector
                minNeighbors=8,  # Stricter than face — eyes are smaller/noisier
                minSize=(25, 25)  # Minimum eye window 25×25 px
            )

            # Process at most two eye detections (left and right)
            for ex, ey, ew, eh in eyes[:2]:
                # Extract eye region from color face crop
                crop = face_color[ey:ey + eh, ex:ex + ew]
                # Skip empty crops from bad detections
                if crop.size > 0:
                    eye_crops.append(normalize_eye_crop(crop))

                # Draw yellow rectangle around each detected eye on main frame
                cv2.rectangle(
                    frame,  # Full color frame for overlay
                    (x + ex, y + ey),  # Eye box top-left in frame coordinates
                    (x + ex + ew, y + ey + eh),  # Eye box bottom-right
                    (255, 255, 0),  # Cyan/yellow BGR
                    2  # Box line width
                )

        # Current time for inference throttling and closure duration math
        current_time = time.time()

        # Run CNN at most every 0.20 seconds when eye crops are available
        if len(eye_crops) > 0 and current_time - last_prediction_time >= 0.20:
            # Collect softmax outputs from each eye crop
            probs = []
            for crop in eye_crops:
                input_eye = preprocess_crop(crop)
                pred = model.predict(input_eye, verbose=0)[0]
                probs.append(pred)

            # Average probabilities across eyes for a single fused prediction
            avg_pred = np.mean(np.array(probs), axis=0)
            predicted_index = int(np.argmax(avg_pred))
            confidence = float(np.max(avg_pred))
            label = labels[str(predicted_index)]
            # Record inference time to enforce 0.20 s throttle
            last_prediction_time = current_time

        # Blink vs drowsiness logic — treat "Closed" only when model is confident (>= 0.70)
        is_closed = (label == "Closed" and confidence >= 0.70)

        if is_closed:
            # Start closure timer on first closed frame of this episode
            if closed_start_time is None:
                closed_start_time = current_time
            # Update live closure duration in milliseconds for HUD and drowsiness check
            closed_duration_ms = int((current_time - closed_start_time) * 1000)

            # Long closure crosses drowsiness threshold → HIGH RISK
            if closed_duration_ms >= DROWSY_MS:
                eye_state_text = "Drowsy (long eye closure)"
                risk = "HIGH RISK"
            else:
                # Shorter closure still accumulating — may be blink or early drowsiness
                eye_state_text = "Blink/Checking"
                risk = "LOW RISK"
        else:
            # Eyes just opened — if we were tracking closure, evaluate whether it was a blink
            if closed_start_time is not None:
                total_closed_ms = int((current_time - closed_start_time) * 1000)
                if BLINK_MIN_MS <= total_closed_ms <= BLINK_MAX_MS:
                    # Closure duration fell in blink window — count one blink
                    blink_count += 1

            # Reset closure tracking when eyes are open
            closed_start_time = None
            closed_duration_ms = 0
            eye_state_text = "Open"
            risk = "LOW RISK"

        # Default HUD color green (safe)
        color = (0, 255, 0)
        # Red text/boxes when drowsiness HIGH RISK is active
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
        # Draw blink/drowsy/open state description
        cv2.putText(
            frame,
            f"Eye State: {eye_state_text}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            color,
            2
        )
        # Show how long eyes have been closed in the current episode
        cv2.putText(
            frame,
            f"Closed Duration: {closed_duration_ms} ms",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            color,
            2
        )
        # Show cumulative blink count for the session
        cv2.putText(
            frame,
            f"Blink Count: {blink_count}",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2
        )
        # Show current risk tier
        cv2.putText(
            frame,
            f"Risk Level: {risk}",
            (20, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            color,
            2
        )

        # Display annotated frame in named window
        cv2.imshow("Live Eye State Monitor", frame)

        # Exit when user presses 'q'
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Release camera resource
    camera.release()
    # Close all OpenCV windows
    cv2.destroyAllWindows()


# Execute main when run as script
if __name__ == "__main__":
    # Invoke main loop when file is run as a script
    main()
