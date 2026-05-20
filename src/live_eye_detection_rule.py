import cv2
import time


BLINK_MIN_FRAMES = 2
BLINK_MAX_FRAMES = 8
DROWSY_FRAMES_LIMIT = 18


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

    closed_counter = 0
    blink_count = 0
    last_state = "Open"

    print("Live eye detection started. Press q to quit.")

    while True:
        ret, frame = camera.read()

        if not ret:
            print("Could not read frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(100, 100)
        )

        eye_state = "No Face"
        risk = "LOW RISK"
        color = (0, 255, 0)
        eyes_detected = 0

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
                if BLINK_MIN_FRAMES <= closed_counter <= BLINK_MAX_FRAMES:
                    blink_count += 1

                closed_counter = 0
                eye_state = "Open"
                risk = "LOW RISK"
                color = (0, 255, 0)
                last_state = "Open"

            else:
                closed_counter += 1

                if closed_counter >= DROWSY_FRAMES_LIMIT:
                    eye_state = "Drowsy"
                    risk = "HIGH RISK"
                    color = (0, 0, 255)
                    last_state = "Drowsy"
                else:
                    eye_state = "Blink/Checking"
                    risk = "LOW RISK"
                    color = (0, 255, 255)
                    last_state = "Blink"

        cv2.putText(
            frame,
            f"Eye State: {eye_state}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.putText(
            frame,
            f"Eyes Detected: {eyes_detected}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.putText(
            frame,
            f"Closed Frames: {closed_counter}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.putText(
            frame,
            f"Blinks: {blink_count}",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Risk Level: {risk}",
            (20, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.imshow("Blink vs Drowsiness Monitor", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
