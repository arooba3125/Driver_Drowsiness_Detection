import time
import cv2


EYE_CLOSED_TIME_MS = 800
BLINK_MIN_MS = 100
BLINK_MAX_MS = 400

MOUTH_RATIO_THRESHOLD = 0.45
YAWN_TIME_MS = 1000


def main():
    camera = cv2.VideoCapture(0, cv2.CAP_ANY)

    if not camera.isOpened():
        print("Could not open webcam.")
        return

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye.xml"
    )

    mouth_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_smile.xml"
    )

    eye_closed_start = None
    mouth_open_start = None

    blink_count = 0
    yawn_count = 0
    yawn_active = False

    print("Measurement monitor started. Press q to quit.")

    while True:
        ret, frame = camera.read()

        if not ret:
            break

        current_time = time.time()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(100, 100)
        )

        eye_state = "No Face"
        yawn_state = "No Face"
        risk = "LOW RISK"
        color = (0, 255, 0)

        eyes_detected = 0
        eye_closed_ms = 0
        mouth_ratio = 0.0
        yawn_ms = 0

        if len(faces) > 0:
            x, y, w, h = faces[0]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)

            upper_face_gray = gray[y:y + h // 2, x:x + w]
            upper_face_color = frame[y:y + h // 2, x:x + w]

            eyes = eye_cascade.detectMultiScale(
                upper_face_gray,
                scaleFactor=1.1,
                minNeighbors=6,
                minSize=(25, 25)
            )

            eyes_detected = len(eyes)

            for ex, ey, ew, eh in eyes[:2]:
                cv2.rectangle(
                    upper_face_color,
                    (ex, ey),
                    (ex + ew, ey + eh),
                    (0, 255, 255),
                    2
                )

            if eyes_detected >= 1:
                if eye_closed_start is not None:
                    closed_duration = int((current_time - eye_closed_start) * 1000)

                    if BLINK_MIN_MS <= closed_duration <= BLINK_MAX_MS:
                        blink_count += 1

                eye_closed_start = None
                eye_closed_ms = 0
                eye_state = "Open"
            else:
                if eye_closed_start is None:
                    eye_closed_start = current_time

                eye_closed_ms = int((current_time - eye_closed_start) * 1000)

                if eye_closed_ms >= EYE_CLOSED_TIME_MS:
                    eye_state = "Drowsy"
                    risk = "HIGH RISK"
                    color = (0, 0, 255)
                else:
                    eye_state = "Blink/Checking"
                    color = (0, 255, 255)

            lower_face_gray = gray[y + h // 2:y + h, x:x + w]
            lower_face_color = frame[y + h // 2:y + h, x:x + w]

            mouths = mouth_cascade.detectMultiScale(
                lower_face_gray,
                scaleFactor=1.3,
                minNeighbors=15,
                minSize=(40, 25)
            )

            mouth_open = False

            if len(mouths) > 0:
                mx, my, mw, mh = max(mouths, key=lambda box: box[2] * box[3])
                mouth_ratio = mh / float(mw)

                cv2.rectangle(
                    lower_face_color,
                    (mx, my),
                    (mx + mw, my + mh),
                    (0, 255, 255),
                    2
                )

                if mouth_ratio >= MOUTH_RATIO_THRESHOLD:
                    mouth_open = True

            if mouth_open:
                if mouth_open_start is None:
                    mouth_open_start = current_time

                yawn_ms = int((current_time - mouth_open_start) * 1000)

                if yawn_ms >= YAWN_TIME_MS:
                    yawn_state = "Yawning"
                    risk = "MEDIUM RISK" if risk != "HIGH RISK" else risk
                    color = (0, 0, 255)

                    if not yawn_active:
                        yawn_count += 1
                        yawn_active = True
                else:
                    yawn_state = "Mouth Open"
            else:
                mouth_open_start = None
                yawn_ms = 0
                yawn_active = False
                yawn_state = "No Yawn"

        cv2.putText(frame, f"Eye State: {eye_state}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

        cv2.putText(frame, f"Eyes Detected: {eyes_detected}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.putText(frame, f"Eye Closed Duration: {eye_closed_ms} ms", (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.putText(frame, f"Yawn State: {yawn_state}", (20, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.putText(frame, f"Mouth Ratio: {mouth_ratio:.2f}", (20, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.putText(frame, f"Yawn Duration: {yawn_ms} ms", (20, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.putText(frame, f"Blinks: {blink_count} | Yawns: {yawn_count}", (20, 280),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, f"Risk Level: {risk}", (20, 320),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Driver Drowsiness Measurement Monitor", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
