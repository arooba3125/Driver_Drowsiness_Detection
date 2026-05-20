import cv2


YAWN_FRAMES_LIMIT = 10
MOUTH_CLOSED_FRAMES_LIMIT = 8
MOUTH_HEIGHT_RATIO_THRESHOLD = 0.60


def main():
    camera = cv2.VideoCapture(0, cv2.CAP_ANY)

    if not camera.isOpened():
        print("Could not open webcam.")
        return

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    mouth_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_smile.xml"
    )

    yawn_open_counter = 0
    mouth_closed_counter = 0
    yawn_count = 0
    is_yawning = False

    print("Live yawn detection started. Press q to quit.")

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

        yawn_state = "No Face"
        risk = "LOW RISK"
        color = (0, 255, 0)
        mouth_ratio = 0.0

        if len(faces) > 0:
            x, y, w, h = faces[0]

            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)

            lower_face_gray = gray[y + h // 2:y + h, x:x + w]
            lower_face_color = frame[y + h // 2:y + h, x:x + w]

            mouths = mouth_cascade.detectMultiScale(
                lower_face_gray,
                scaleFactor=1.3,
                minNeighbors=20,
                minSize=(45, 25)
            )

            mouth_is_open = False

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

                if mouth_ratio >= MOUTH_HEIGHT_RATIO_THRESHOLD:
                    mouth_is_open = True

            if mouth_is_open:
                yawn_open_counter += 1
                mouth_closed_counter = 0
            else:
                mouth_closed_counter += 1

                if not is_yawning:
                    yawn_open_counter = 0

            if not is_yawning and yawn_open_counter >= YAWN_FRAMES_LIMIT:
                is_yawning = True
                yawn_count += 1

            if is_yawning and mouth_closed_counter >= MOUTH_CLOSED_FRAMES_LIMIT:
                is_yawning = False
                yawn_open_counter = 0

            if is_yawning:
                yawn_state = "Yawning"
                risk = "MEDIUM RISK"
                color = (0, 0, 255)
            else:
                yawn_state = "No Yawn"
                risk = "LOW RISK"
                color = (0, 255, 0)

        cv2.putText(
            frame,
            f"Yawn State: {yawn_state}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.putText(
            frame,
            f"Mouth Ratio: {mouth_ratio:.2f}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.putText(
            frame,
            f"Open Frames: {yawn_open_counter}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.putText(
            frame,
            f"Closed Frames: {mouth_closed_counter}",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.putText(
            frame,
            f"Yawn Count: {yawn_count}",
            (20, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Risk Level: {risk}",
            (20, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.imshow("Live Yawn Detection Monitor", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
