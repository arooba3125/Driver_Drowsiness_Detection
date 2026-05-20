import json
import threading
import time

import cv2
import numpy as np
import tensorflow as tf
from alarm import AlarmController
from monitor_logger import MonitorLogger
from xai_utils import make_gradcam_heatmap, overlay_gradcam_on_bgr_image


EYE_MODEL_PATH = "models/improved_eye_state_model.h5"
EYE_LABELS_PATH = "models/improved_eye_class_labels.json"

YAWN_MODEL_PATH = "models/yawn_detection_model.h5"
YAWN_LABELS_PATH = "models/yawn_class_labels.json"

IMAGE_SIZE = (224, 224)
INFER_EVERY_N_FRAMES = 3

BLINK_MIN_FRAMES = 2
BLINK_MAX_FRAMES = 8
DROWSY_FRAMES = 18

ALARM_TRIGGER_FRAMES = 30


class CameraStream:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src, cv2.CAP_ANY)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.grabbed, self.frame = self.cap.read()
        self.stopped = False
        self.lock = threading.Lock()

    def start(self):
        threading.Thread(target=self.update, daemon=True).start()
        return self

    def update(self):
        while not self.stopped:
            grabbed, frame = self.cap.read()
            with self.lock:
                self.grabbed = grabbed
                self.frame = frame

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return self.grabbed, self.frame.copy()

    def stop(self):
        self.stopped = True
        time.sleep(0.05)
        self.cap.release()


def load_labels(path):
    with open(path, "r") as f:
        return json.load(f)


def preprocess_crop(crop):
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, IMAGE_SIZE)
    arr = resized / 255.0
    return np.expand_dims(arr, axis=0)


def normalize_eye_crop(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def get_fused_risk(eye_drowsy, yawn_label, yawn_conf):
    if eye_drowsy:
        return "HIGH RISK"
    if yawn_label == "yawn" and yawn_conf >= 0.75:
        return "MEDIUM RISK"
    return "LOW RISK"


def main():
    eye_model = tf.keras.models.load_model(EYE_MODEL_PATH)
    yawn_model = tf.keras.models.load_model(YAWN_MODEL_PATH)

    eye_labels = load_labels(EYE_LABELS_PATH)
    yawn_labels = load_labels(YAWN_LABELS_PATH)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye.xml"
    )

    stream = CameraStream(0).start()
    alarm = AlarmController()
    logger = MonitorLogger(log_dir="logs", evidence_dir="evidence", evidence_cooldown_sec=3.0)

    print("Live combined monitor (fast mode + XAI) started. Press q to quit.")

    eye_label = "Starting..."
    eye_conf = 0.0
    yawn_label = "Starting..."
    yawn_conf = 0.0

    frame_id = 0
    closed_frames = 0
    blink_count = 0
    eye_state_text = "Checking"
    eye_drowsy = False

    high_risk_frames = 0
    risk = "LOW RISK"

    eye_xai_view = None
    yawn_xai_view = None

    try:
        while True:
            ret, frame = stream.read()
            if not ret or frame is None:
                continue

            frame_id += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(90, 90)
            )

            eye_crops = []
            mouth_crop = None
            eye_xai_view = None
            yawn_xai_view = None

            if len(faces) > 0:
                x, y, w, h = faces[0]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)

                face_gray = gray[y:y + h, x:x + w]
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
                        (0, 255, 255),
                        2
                    )

                mx1 = int(0.25 * w)
                mx2 = int(0.75 * w)
                my1 = int(0.58 * h)
                my2 = int(0.92 * h)
                mouth_crop = face_color[my1:my2, mx1:mx2]
                cv2.rectangle(frame, (x + mx1, y + my1), (x + mx2, y + my2), (255, 0, 255), 2)

            if frame_id % INFER_EVERY_N_FRAMES == 0:
                if len(eye_crops) > 0:
                    probs = []
                    for i, c in enumerate(eye_crops):
                        eye_input = preprocess_crop(c)
                        pred = eye_model.predict(eye_input, verbose=0)[0]
                        probs.append(pred)

                        if eye_xai_view is None and i == 0:
                            eye_idx_local = int(np.argmax(pred))
                            eye_heatmap = make_gradcam_heatmap(
                                eye_input,
                                eye_model,
                                pred_index=eye_idx_local
                            )
                            eye_xai_view = overlay_gradcam_on_bgr_image(c, eye_heatmap, alpha=0.45)

                    avg_eye = np.mean(np.array(probs), axis=0)
                    eye_idx = int(np.argmax(avg_eye))
                    eye_label = eye_labels[str(eye_idx)]
                    eye_conf = float(np.max(avg_eye))

                if mouth_crop is not None and mouth_crop.size > 0:
                    yawn_input = preprocess_crop(mouth_crop)
                    y_pred = yawn_model.predict(yawn_input, verbose=0)[0]
                    y_idx = int(np.argmax(y_pred))
                    yawn_label = yawn_labels[str(y_idx)]
                    yawn_conf = float(np.max(y_pred))

                    yawn_heatmap = make_gradcam_heatmap(
                        yawn_input,
                        yawn_model,
                        pred_index=y_idx
                    )
                    yawn_xai_view = overlay_gradcam_on_bgr_image(mouth_crop, yawn_heatmap, alpha=0.45)

            is_closed = (eye_label == "Closed" and eye_conf >= 0.70)

            if is_closed:
                closed_frames += 1
                if closed_frames >= DROWSY_FRAMES:
                    eye_state_text = "Drowsy (long eye closure)"
                    eye_drowsy = True
                else:
                    eye_state_text = "Blink/Checking"
                    eye_drowsy = False
            else:
                if BLINK_MIN_FRAMES <= closed_frames <= BLINK_MAX_FRAMES:
                    blink_count += 1
                closed_frames = 0
                eye_state_text = "Open"
                eye_drowsy = False

            risk = get_fused_risk(eye_drowsy, yawn_label, yawn_conf)

            if risk == "HIGH RISK":
                high_risk_frames += 1
                if high_risk_frames >= ALARM_TRIGGER_FRAMES:
                    alarm.start()
            else:
                high_risk_frames = 0
                alarm.stop()

            reasons = []
            if eye_drowsy:
                reasons.append(f"Eyes closed for {closed_frames} frames")
            if yawn_label == "yawn" and yawn_conf >= 0.75:
                reasons.append(f"Yawn confidence {yawn_conf:.2f}")
            if not reasons:
                reasons.append("No drowsiness indicators")

            logger.maybe_log_row(
                eye_label=eye_label,
                eye_conf=eye_conf,
                yawn_label=yawn_label,
                yawn_conf=yawn_conf,
                closed_frames=closed_frames,
                blink_count=blink_count,
                risk=risk,
                reasons=reasons,
                interval_sec=0.5
            )

            logger.maybe_save_evidence(
                risk=risk,
                frame=frame,
                eye_xai_view=eye_xai_view,
                yawn_xai_view=yawn_xai_view
            )

            color = (0, 255, 0)
            if risk == "MEDIUM RISK":
                color = (0, 255, 255)
            if risk == "HIGH RISK":
                color = (0, 0, 255)

            cv2.putText(frame, f"Eye Label: {eye_label} ({eye_conf:.2f})", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, f"Eye State: {eye_state_text}", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, f"Closed Frames: {closed_frames}", (20, 105),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, f"Blinks: {blink_count}", (20, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.putText(frame, f"Yawn: {yawn_label} ({yawn_conf:.2f})", (20, 175),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, f"Risk: {risk}", (20, 210),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            cv2.putText(frame, f"High Risk Frames: {high_risk_frames}", (20, 245),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            cv2.putText(frame, "Why:", (20, 280),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            y_text = 310
            for reason in reasons:
                cv2.putText(frame, f"- {reason}", (20, y_text),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                y_text += 28

            cv2.imshow("Live Combined Driver Monitor (Fast + XAI)", frame)

            if eye_xai_view is not None:
                cv2.imshow("XAI Eye Grad-CAM", eye_xai_view)
            if yawn_xai_view is not None:
                cv2.imshow("XAI Yawn Grad-CAM", yawn_xai_view)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        alarm.stop()
        stream.stop()
        logger.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()