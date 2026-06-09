# Import json to load eye and yawn class label maps from disk
import json
# Import threading for thread-safe camera frame capture in CameraStream
import threading
# Import time for sleep during camera shutdown and implicit timing in the main loop
import time

# Import OpenCV for webcam, Haar cascades, drawing HUD, and displaying frames/XAI views
import cv2
# Import NumPy for averaging eye predictions and building model input tensors
import numpy as np
# Import TensorFlow/Keras to load and run eye-state and yawn CNN models
import tensorflow as tf
# Import AlarmController to sound audible alerts on sustained HIGH RISK
from alarm import AlarmController
# Import NLP incident analyzer for optional text-based risk fusion (press 'i')
from incident_bert import build_incident_analyzer, analyze_incident
# Import CSV/evidence logger for periodic metrics and high-risk snapshots
from monitor_logger import MonitorLogger
# Import Grad-CAM helpers for explainable AI overlays on eye and mouth crops
from xai_utils import make_gradcam_heatmap, overlay_gradcam_on_bgr_image


# Path to fine-tuned Keras model that classifies eye crops as Open/Closed
EYE_MODEL_PATH = "models/improved_eye_state_model.h5"
# JSON mapping from eye class index to label name
EYE_LABELS_PATH = "models/improved_eye_class_labels.json"

# Path to Keras model that classifies mouth crops as yawn/no_yawn
YAWN_MODEL_PATH = "models/yawn_detection_model.h5"
# JSON mapping from yawn class index to label name
YAWN_LABELS_PATH = "models/yawn_class_labels.json"

# Spatial size both CNN models expect after resize (must match training)
IMAGE_SIZE = (224, 224)
# Run expensive CNN inference only every N frames to keep the loop fast
INFER_EVERY_N_FRAMES = 4
# Grad-CAM is much slower than predict — run it less often than CNN inference
XAI_EVERY_N_FRAMES = 15
# Haar detection on downscaled grayscale (0.5 = half width/height, ~4x faster)
DETECT_SCALE = 0.5
# Reuse last face box between full Haar scans
DETECT_EVERY_N_FRAMES = 2
# Reuse last eye boxes between eye Haar scans inside the face ROI
EYE_DETECT_EVERY_N_FRAMES = 3
# Keep tracking face for a few frames when Haar briefly misses
MAX_STALE_FACE_FRAMES = 10
# Lower webcam resolution = faster capture + faster Haar (set 0,0 to use camera default)
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
# Separate XAI windows add UI cost; set False for maximum FPS
SHOW_XAI_WINDOWS = True

# Minimum consecutive closed-eye frames to count as a blink (not noise)
BLINK_MIN_FRAMES = 2
# Maximum consecutive closed-eye frames still classified as blink (below drowsy threshold)
BLINK_MAX_FRAMES = 8
# Consecutive closed-eye frames at or above this count triggers eye_drowsy flag
DROWSY_FRAMES = 18

# Consecutive HIGH RISK frames required before starting the audible alarm
ALARM_TRIGGER_FRAMES = 30


# Background-threaded webcam reader so main loop always gets the latest frame with minimal lag
class CameraStream:
    # Open camera, read first frame, initialize lock and stopped flag
    def __init__(self, src=0, width=0, height=0):
        # VideoCapture on camera index src (0 = default webcam) with auto backend
        self.cap = cv2.VideoCapture(src, cv2.CAP_ANY)
        # Buffer size 1 reduces latency by discarding stale queued frames
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if width > 0 and height > 0:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # Read one frame immediately so read() has valid data before update thread starts
        self.grabbed, self.frame = self.cap.read()
        # Flag signaling the background update loop to exit
        self.stopped = False
        # Lock protecting shared grabbed/frame fields between update and read threads
        self.lock = threading.Lock()

    # Spawn daemon update thread and return self for chaining (.start())
    def start(self):
        # Daemon=True ensures thread dies when main program exits without join
        threading.Thread(target=self.update, daemon=True).start()
        # Return self so caller can write CameraStream(0).start()
        return self

    # Continuously read frames in background until stop() is called
    def update(self):
        # Loop until stop() sets stopped=True
        while not self.stopped:
            # Blocking read of next camera frame
            grabbed, frame = self.cap.read()
            # Atomically publish latest frame to readers
            with self.lock:
                self.grabbed = grabbed
                self.frame = frame

    # Thread-safe read returning a copy of the latest frame (avoids mutation races)
    def read(self):
        # Acquire lock before reading shared frame state
        with self.lock:
            # No frame yet (startup failure or camera error)
            if self.frame is None:
                return False, None
            # Return success flag and defensive copy so caller cannot mutate shared buffer
            return self.grabbed, self.frame.copy()

    # Signal update thread to stop, brief sleep, then release camera hardware
    def stop(self):
        # Tell background update loop to exit on next iteration
        self.stopped = True
        # Short pause lets update thread observe stopped before cap.release()
        time.sleep(0.05)
        self.cap.release()


# Load JSON label map from path (shared by eye and yawn models)
def load_labels(path):
    # Open label JSON file in read mode
    with open(path, "r") as f:
        # Parse JSON into Python dict mapping index strings to class names
        return json.load(f)


# Standard CNN preprocessing: BGR crop → RGB resize → normalize → batch dim
def preprocess_crop(crop):
    # Convert BGR webcam crop to RGB as used during model training
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    # Resize to fixed IMAGE_SIZE expected by model input layer
    resized = cv2.resize(rgb, IMAGE_SIZE)
    # Normalize pixel values from 0-255 to 0.0-1.0 float range
    arr = resized / 255.0
    # Add batch dimension: shape (1, H, W, 3) for predict()
    return np.expand_dims(arr, axis=0)


# Stack multiple crops into one batch tensor for a single model forward pass
def preprocess_crops_batch(crops):
    batch = [preprocess_crop(c)[0] for c in crops]
    return np.stack(batch, axis=0).astype(np.float32)


# tf.function-wrapped forward pass (faster than repeated model.predict)
def make_fast_predictor(model):
    @tf.function(reduce_retracing=True)
    def _predict(x):
        return model(x, training=False)

    return _predict


# Histogram-equalize eye crop in grayscale for more robust CNN input under varying light
def normalize_eye_crop(crop):
    # Reduce eye crop to grayscale for histogram equalization
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Spread intensity histogram to improve contrast in low/uneven lighting
    gray = cv2.equalizeHist(gray)
    # Convert back to 3-channel BGR so downstream preprocess_crop path is unchanged
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# Fuse computer-vision signals into a single CV risk tier (eye drowsy dominates)
def get_fused_risk(eye_drowsy, yawn_label, yawn_conf):
    # Prolonged eye closure is the strongest CV drowsiness signal
    if eye_drowsy:
        return "HIGH RISK"
    # High-confidence yawn is a secondary moderate-risk indicator
    if yawn_label == "yawn" and yawn_conf >= 0.75:
        return "MEDIUM RISK"
    # No strong CV indicators present
    return "LOW RISK"


# Take the higher of CV risk and NLP incident risk for final fused risk
def fuse_final_risk(cv_risk, nlp_risk):
    # Numeric ordering enables safe max comparison between risk strings
    order = {"LOW RISK": 0, "MEDIUM RISK": 1, "HIGH RISK": 2}
    # Return whichever tier has higher rank (safety: either modality can escalate)
    return cv_risk if order[cv_risk] >= order[nlp_risk] else nlp_risk


# Main integrated monitor: eye CNN + yawn CNN + Grad-CAM XAI + BERT NLP + alarm + logging
def main():
    # Load eye open/closed classifier from disk
    eye_model = tf.keras.models.load_model(EYE_MODEL_PATH)
    # Load yawn/no-yawn mouth classifier from disk
    yawn_model = tf.keras.models.load_model(YAWN_MODEL_PATH)

    # Decode eye model argmax indices to "Open"/"Closed" strings
    eye_labels = load_labels(EYE_LABELS_PATH)
    # Decode yawn model argmax indices to "yawn"/"no_yawn" strings
    yawn_labels = load_labels(YAWN_LABELS_PATH)

    # Haar cascade for frontal face detection in grayscale frames
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"  # Bundled frontal-face Haar cascade
    )
    # Haar cascade for eye detection inside face ROI
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye.xml"  # Bundled eye Haar cascade
    )

    # Fast batched inference (avoids predict() overhead each crop)
    eye_predict = make_fast_predictor(eye_model)
    yawn_predict = make_fast_predictor(yawn_model)

    # Start threaded webcam on device 0 at reduced resolution for speed
    stream = CameraStream(0, width=CAMERA_WIDTH, height=CAMERA_HEIGHT).start()
    # Audible alarm controller (starts after sustained HIGH RISK)
    alarm = AlarmController()
    # CSV logger and high-risk evidence saver with 3 s cooldown between snapshots
    logger = MonitorLogger(log_dir="logs", evidence_dir="evidence", evidence_cooldown_sec=3.0)

    # Pre-load BERT tokenizer, model, and label map for on-demand incident text analysis
    incident_clf = build_incident_analyzer()
    # Last submitted incident text (default placeholder until user presses 'i')
    incident_text = "None"
    # BERT top predicted incident class label
    incident_label = "None"
    # Confidence of BERT top prediction
    incident_conf = 0.0
    # Fused NLP risk tier from analyze_incident (BERT + rules)
    incident_risk = "LOW RISK"

    print(
        "Live combined monitor started. Press q to quit, i for incident text.\n"
        f"Perf: camera {CAMERA_WIDTH}x{CAMERA_HEIGHT}, detect scale {DETECT_SCALE}, "
        f"face every {DETECT_EVERY_N_FRAMES}f, CNN every {INFER_EVERY_N_FRAMES}f, "
        f"Grad-CAM every {XAI_EVERY_N_FRAMES}f."
    )

    # HUD placeholder until first eye inference
    eye_label = "Starting..."
    eye_conf = 0.0
    # HUD placeholder until first yawn inference
    yawn_label = "Starting..."
    yawn_conf = 0.0

    # Monotonic frame counter for INFER_EVERY_N_FRAMES throttling
    frame_id = 0
    # Consecutive frames eyes classified closed (resets when eyes open)
    closed_frames = 0
    # Count of blinks detected via closed_frames window
    blink_count = 0
    # Human-readable eye state for HUD
    eye_state_text = "Checking"
    # True when closed_frames >= DROWSY_FRAMES
    eye_drowsy = False

    # Consecutive frames final risk was HIGH (for alarm debouncing)
    high_risk_frames = 0
    # Risk from CV fusion only (eye + yawn)
    cv_risk = "LOW RISK"
    # Final fused risk (max of cv_risk and incident_risk)
    risk = "LOW RISK"

    # Grad-CAM overlay for first eye crop (shown in separate window / saved as evidence)
    eye_xai_view = None
    # Grad-CAM overlay for mouth crop
    yawn_xai_view = None

    # Cached Haar results between detection frames
    last_face = None
    last_eyes = []
    stale_face_frames = 0

    # try/finally ensures cleanup even if loop breaks on error
    try:
        # Main video processing loop
        while True:
            # Read latest frame from background camera thread
            ret, frame = stream.read()
            # Skip iteration if camera read failed or frame is empty
            if not ret or frame is None:
                continue

            # Increment frame counter used for inference throttling
            frame_id += 1
            # Grayscale copy for Haar cascades
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            run_face_detect = (
                last_face is None
                or frame_id % DETECT_EVERY_N_FRAMES == 0
            )
            if run_face_detect:
                small_gray = cv2.resize(
                    gray, (0, 0),
                    fx=DETECT_SCALE, fy=DETECT_SCALE,
                    interpolation=cv2.INTER_LINEAR,
                )
                inv = 1.0 / DETECT_SCALE
                faces = face_cascade.detectMultiScale(
                    small_gray,
                    scaleFactor=1.15,
                    minNeighbors=4,
                    minSize=(45, 45),
                    flags=cv2.CASCADE_SCALE_IMAGE,
                )
                if len(faces) > 0:
                    fx, fy, fw, fh = faces[0]
                    last_face = (
                        int(fx * inv), int(fy * inv),
                        int(fw * inv), int(fh * inv),
                    )
                    stale_face_frames = 0
                else:
                    stale_face_frames += 1
                    if stale_face_frames > MAX_STALE_FACE_FRAMES:
                        last_face = None
                        last_eyes = []

            # Eye crops to classify this frame (up to two)
            eye_crops = []
            # Fixed mouth ROI crop (geometry-based, not cascade)
            mouth_crop = None

            # Process cached or freshly detected face (single-driver assumption)
            if last_face is not None:
                x, y, w, h = last_face
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)

                face_gray = gray[y:y + h, x:x + w]
                face_color = frame[y:y + h, x:x + w]

                run_eye_detect = (
                    len(last_eyes) == 0
                    or frame_id % EYE_DETECT_EVERY_N_FRAMES == 0
                )
                if run_eye_detect:
                    eyes = eye_cascade.detectMultiScale(
                        face_gray,
                        scaleFactor=1.15,
                        minNeighbors=6,
                        minSize=(20, 20),
                        flags=cv2.CASCADE_SCALE_IMAGE,
                    )
                    last_eyes = [tuple(e) for e in eyes[:2]]

                for ex, ey, ew, eh in last_eyes:
                    crop = face_color[ey:ey + eh, ex:ex + ew]
                    if crop.size > 0:
                        eye_crops.append(normalize_eye_crop(crop))

                    cv2.rectangle(
                        frame,
                        (x + ex, y + ey),
                        (x + ex + ew, y + ey + eh),
                        (0, 255, 255),
                        2,
                    )

                mx1 = int(0.25 * w)
                mx2 = int(0.75 * w)
                my1 = int(0.58 * h)
                my2 = int(0.92 * h)
                mouth_crop = face_color[my1:my2, mx1:mx2]
                cv2.rectangle(
                    frame, (x + mx1, y + my1), (x + mx2, y + my2),
                    (255, 0, 255), 2,
                )

            run_xai = frame_id % XAI_EVERY_N_FRAMES == 0

            # CNN every INFER_EVERY_N_FRAMES; Grad-CAM only on XAI frames
            if frame_id % INFER_EVERY_N_FRAMES == 0:
                if len(eye_crops) > 0:
                    eye_batch = preprocess_crops_batch(eye_crops)
                    eye_preds = eye_predict(eye_batch).numpy()
                    avg_eye = np.mean(eye_preds, axis=0)
                    eye_idx = int(np.argmax(avg_eye))
                    eye_label = eye_labels[str(eye_idx)]
                    eye_conf = float(np.max(avg_eye))

                    if run_xai and SHOW_XAI_WINDOWS:
                        eye_input = preprocess_crop(eye_crops[0])
                        eye_idx_local = int(np.argmax(eye_preds[0]))
                        eye_heatmap = make_gradcam_heatmap(
                            eye_input,
                            eye_model,
                            pred_index=eye_idx_local,
                        )
                        eye_xai_view = overlay_gradcam_on_bgr_image(
                            eye_crops[0], eye_heatmap, alpha=0.45,
                        )

                if mouth_crop is not None and mouth_crop.size > 0:
                    yawn_input = preprocess_crop(mouth_crop)
                    y_pred = yawn_predict(yawn_input).numpy()[0]
                    y_idx = int(np.argmax(y_pred))
                    yawn_label = yawn_labels[str(y_idx)]
                    yawn_conf = float(np.max(y_pred))

                    if run_xai and SHOW_XAI_WINDOWS:
                        yawn_heatmap = make_gradcam_heatmap(
                            yawn_input,
                            yawn_model,
                            pred_index=y_idx,
                        )
                        yawn_xai_view = overlay_gradcam_on_bgr_image(
                            mouth_crop, yawn_heatmap, alpha=0.45,
                        )

            # Treat eyes as closed only when label is Closed AND confidence >= 0.70
            is_closed = (eye_label == "Closed" and eye_conf >= 0.70)

            if is_closed:
                # Accumulate consecutive closed-eye frame count
                closed_frames += 1
                if closed_frames >= DROWSY_FRAMES:
                    # Long closure → drowsiness flag and HIGH CV risk path
                    eye_state_text = "Drowsy (long eye closure)"
                    eye_drowsy = True
                else:
                    # Short closure may still be a blink — not yet drowsy
                    eye_state_text = "Blink/Checking"
                    eye_drowsy = False
            else:
                # Eyes opened — if prior closure was blink-length, increment blink_count
                if BLINK_MIN_FRAMES <= closed_frames <= BLINK_MAX_FRAMES:
                    blink_count += 1
                # Reset closed-frame streak when eyes are open
                closed_frames = 0
                eye_state_text = "Open"
                eye_drowsy = False

            # Compute CV-only risk from eye drowsiness and yawn signals
            cv_risk = get_fused_risk(eye_drowsy, yawn_label, yawn_conf)
            # Merge CV risk with NLP incident risk (whichever is higher wins)
            risk = fuse_final_risk(cv_risk, incident_risk)

            # Debounced alarm: require sustained HIGH RISK before beeping
            if risk == "HIGH RISK":
                # Increment streak counter while HIGH RISK persists
                high_risk_frames += 1
                # Start alarm only after ALARM_TRIGGER_FRAMES consecutive HIGH RISK frames
                if high_risk_frames >= ALARM_TRIGGER_FRAMES:
                    alarm.start()
            else:
                # Reset streak when risk drops below HIGH
                high_risk_frames = 0
                # Silence alarm immediately when no longer HIGH RISK
                alarm.stop()

            # Build human-readable explanation list for HUD and CSV log
            reasons = []
            if eye_drowsy:
                reasons.append(f"Eyes closed for {closed_frames} frames")
            if yawn_label == "yawn" and yawn_conf >= 0.75:
                reasons.append(f"Yawn confidence {yawn_conf:.2f}")
            if incident_risk != "LOW RISK":
                reasons.append(f"NLP incident: {incident_label} ({incident_conf:.2f})")
            if not reasons:
                # Fallback message when no active risk contributors
                reasons.append("No drowsiness indicators")

            # Append CSV row at most every 0.5 s with current metrics
            logger.maybe_log_row(
                eye_label=eye_label,  # Latest eye class
                eye_conf=eye_conf,  # Eye softmax max
                yawn_label=yawn_label,  # Latest yawn class
                yawn_conf=yawn_conf,  # Yawn softmax max
                closed_frames=closed_frames,  # Consecutive closed frames
                blink_count=blink_count,  # Session blink total
                risk=risk,  # Final fused risk
                reasons=reasons,  # Explanation strings
                interval_sec=0.5  # CSV throttle interval
            )

            # Save JPEG evidence bundle on HIGH RISK subject to cooldown
            logger.maybe_save_evidence(
                risk=risk,  # Only saves when HIGH RISK
                frame=frame,  # Annotated main camera frame
                eye_xai_view=eye_xai_view,  # Optional eye Grad-CAM JPEG
                yawn_xai_view=yawn_xai_view  # Optional yawn Grad-CAM JPEG
            )

            # Default HUD color green (LOW RISK)
            color = (0, 255, 0)
            if risk == "MEDIUM RISK":
                # Yellow for medium risk
                color = (0, 255, 255)
            if risk == "HIGH RISK":
                # Red for high risk
                color = (0, 0, 255)

            # Draw eye CNN label and confidence on main frame
            cv2.putText(frame, f"Eye Label: {eye_label} ({eye_conf:.2f})", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)  # Eye CNN label line
            # Draw blink/drowsy/open state text
            cv2.putText(frame, f"Eye State: {eye_state_text}", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)  # Eye state machine output
            # Draw consecutive closed-frame counter
            cv2.putText(frame, f"Closed Frames: {closed_frames}", (20, 105),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)  # Closed-frame streak
            # Draw cumulative blink count in white
            cv2.putText(frame, f"Blinks: {blink_count}", (20, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)  # Blink counter

            # Draw yawn model output
            cv2.putText(frame, f"Yawn: {yawn_label} ({yawn_conf:.2f})", (20, 175),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)  # Yawn CNN output
            # Draw CV-only fused risk tier
            cv2.putText(frame, f"CV Risk: {cv_risk}", (20, 210),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)  # Vision-only risk
            # Draw NLP incident risk tier (from last 'i' input)
            cv2.putText(frame, f"NLP Risk: {incident_risk}", (20, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)  # Text incident risk
            # Draw final merged risk (larger font for emphasis)
            cv2.putText(frame, f"Final Risk: {risk}", (20, 270),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)  # Combined CV+NLP risk
            # Draw alarm debounce counter toward ALARM_TRIGGER_FRAMES
            cv2.putText(frame, f"High Risk Frames: {high_risk_frames}", (20, 300),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)  # Alarm countdown
            # Hint for NLP incident text input hotkey
            cv2.putText(frame, "Press 'i' to input incident text", (20, 330),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)  # Hotkey hint

            # Section header for reason bullets
            cv2.putText(frame, "Why:", (20, 360),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)  # Reasons header
            # Starting Y coordinate for up to three reason lines
            y_text = 390
            # Render at most three reasons to avoid overflowing the frame
            for reason in reasons[:3]:
                cv2.putText(frame, f"- {reason}", (20, y_text),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)  # One bullet reason line
                # Move down 25 px for next reason line
                y_text += 25

            # Show annotated main monitor window
            cv2.imshow("Live Combined Driver Monitor (Fast + XAI + NLP)", frame)

            if SHOW_XAI_WINDOWS:
                if eye_xai_view is not None:
                    cv2.imshow("XAI Eye Grad-CAM", eye_xai_view)
                if yawn_xai_view is not None:
                    cv2.imshow("XAI Yawn Grad-CAM", yawn_xai_view)

            # Poll keyboard for 1 ms; mask to low 8 bits for ASCII key codes
            key = cv2.waitKey(1) & 0xFF

            # Hotkey 'i' opens CLI prompt for incident text NLP analysis
            if key == ord("i"):
                print("\nType incident text and press Enter:")
                # Blocking stdin read for incident narrative (pauses video loop briefly)
                text = input("> ").strip()

                if text:
                    # Run BERT + rules on user-entered incident description
                    result = analyze_incident(text, incident_clf)
                    incident_text = result["text"]
                    incident_label = result["predicted_label"]
                    incident_conf = float(result["confidence"])
                    # Updates fused risk on subsequent frames via fuse_final_risk
                    incident_risk = result["risk"]

                    print(
                        f"Incident -> label={incident_label} conf={incident_conf:.3f} "  # BERT top prediction
                        f"| bert_risk={result['bert_risk']} "  # BERT-only risk tier
                        f"| final_nlp_risk={incident_risk}"  # Fused NLP risk used in monitor
                    )

            # Hotkey 'q' exits the main loop
            if key == ord("q"):
                break

    finally:
        # Ensure alarm is silenced on shutdown
        alarm.stop()
        # Release camera and stop background reader thread
        stream.stop()
        # Close CSV log file handle
        logger.close()
        # Destroy all OpenCV display windows
        cv2.destroyAllWindows()


# Run main() when this module is executed directly (not imported)
if __name__ == "__main__":
    # Launch combined monitor when executed as main script
    main()
