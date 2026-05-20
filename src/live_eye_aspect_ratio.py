import cv2
from cvzone.FaceMeshModule import FaceMeshDetector


EYE_AR_THRESHOLD = 0.25
CLOSED_FRAMES_LIMIT = 10


def euclidean_distance(point1, point2):
    x1, y1 = point1
    x2, y2 = point2
    return ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5


def calculate_eye_aspect_ratio(face, eye_points):
    left_corner = face[eye_points[0]]
    right_corner = face[eye_points[3]]
    top_1 = face[eye_points[1]]
    bottom_1 = face[eye_points[5]]
    top_2 = face[eye_points[2]]
    bottom_2 = face[eye_points[4]]

    horizontal = euclidean_distance(left_corner, right_corner)
    vertical_1 = euclidean_distance(top_1, bottom_1)
    vertical_2 = euclidean_distance(top_2, bottom_2)

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear


def main():
    camera = cv2.VideoCapture(0, cv2.CAP_ANY)

    if not camera.isOpened():
        print("Could not open webcam.")
        return

    detector = FaceMeshDetector(maxFaces=1)

    left_eye_points = [33, 160, 158, 133, 153, 144]
    right_eye_points = [362, 385, 387, 263, 373, 380]

    closed_counter = 0

    print("Live EAR monitor started. Press q to quit.")

    while True:
        ret, frame = camera.read()

        if not ret:
            print("Could not read frame.")
            break

        frame, faces = detector.findFaceMesh(frame, draw=False)

        eye_state = "No Face"
        risk = "LOW RISK"
        color = (0, 255, 0)
        ear = 0.0

        if faces:
            face = faces[0]

            left_ear = calculate_eye_aspect_ratio(face, left_eye_points)
            right_ear = calculate_eye_aspect_ratio(face, right_eye_points)
            ear = (left_ear + right_ear) / 2.0

            for point_id in left_eye_points + right_eye_points:
                x, y = face[point_id]
                cv2.circle(frame, (x, y), 2, (255, 255, 0), cv2.FILLED)

            if ear < EYE_AR_THRESHOLD:
                closed_counter += 1
            else:
                closed_counter = 0

            if closed_counter >= CLOSED_FRAMES_LIMIT:
                eye_state = "Closed"
                risk = "HIGH RISK"
                color = (0, 0, 255)
            else:
                eye_state = "Open"
                risk = "LOW RISK"
                color = (0, 255, 0)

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
            f"EAR: {ear:.2f}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.putText(
            frame,
            f"Risk Level: {risk}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.imshow("Live Eye Aspect Ratio Monitor", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
