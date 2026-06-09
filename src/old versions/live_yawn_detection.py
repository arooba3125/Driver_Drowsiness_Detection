# Import OpenCV for webcam capture, face/mouth detection, drawing overlays, and display
import cv2


# Consecutive frames with mouth open required before declaring a yawn started
YAWN_FRAMES_LIMIT = 10
# Consecutive frames with mouth closed required to end an active yawn event
MOUTH_CLOSED_FRAMES_LIMIT = 8
# Mouth height/width ratio above this threshold counts as "mouth open" (yawn-like geometry)
MOUTH_HEIGHT_RATIO_THRESHOLD = 0.60


# Entry point: rule-based live yawn monitor using Haar cascades (no deep learning model)
def main():
    # Open default webcam with backend auto-selection (CAP_ANY)
    camera = cv2.VideoCapture(0, cv2.CAP_ANY)

    # Abort early if no camera device is available
    if not camera.isOpened():
        print("Could not open webcam.")
        return

    # Haar cascade for frontal face detection in grayscale frames
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"  # Bundled OpenCV frontal-face XML
    )

    # Haar "smile" cascade repurposed here to detect open-mouth geometry in lower face
    mouth_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_smile.xml"  # Bundled smile/mouth cascade XML
    )

    # Counts consecutive open-mouth frames while building toward a yawn trigger
    yawn_open_counter = 0
    # Counts consecutive closed-mouth frames while an yawn is active (to detect yawn end)
    mouth_closed_counter = 0
    # Total number of completed yawn events in this session
    yawn_count = 0
    # Whether a yawn event is currently in progress (open phase not yet closed out)
    is_yawning = False

    print("Live yawn detection started. Press q to quit.")

    # Main video loop — process every frame until user quits or read fails
    while True:
        # Grab next frame from webcam
        ret, frame = camera.read()

        # Exit loop if frame capture failed (camera disconnected or error)
        if not ret:
            print("Could not read frame.")
            break

        # Convert BGR frame to grayscale for faster Haar cascade detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces in the full frame
        faces = face_cascade.detectMultiScale(
            gray,  # Grayscale input image
            scaleFactor=1.1,  # Scale pyramid step — smaller = slower but more thorough
            minNeighbors=5,  # Neighbor votes required to keep a detection
            minSize=(100, 100)  # Ignore faces smaller than 100×100 px
        )

        # Default UI state when no face is visible
        yawn_state = "No Face"
        risk = "LOW RISK"
        color = (0, 255, 0)
        mouth_ratio = 0.0

        # Process only the first detected face (single-driver assumption)
        if len(faces) > 0:
            # Unpack first face rectangle into x, y, width, height
            x, y, w, h = faces[0]

            # Draw cyan rectangle around face on the display frame
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)

            # Lower half of face ROI in grayscale — mouth region for cascade search
            lower_face_gray = gray[y + h // 2:y + h, x:x + w]
            # Matching color ROI for drawing mouth box (mutates frame via lower_face_color view)
            lower_face_color = frame[y + h // 2:y + h, x:x + w]

            # Detect mouth-like regions in lower face using smile cascade parameters
            mouths = mouth_cascade.detectMultiScale(
                lower_face_gray,  # Search only lower half of face for mouth
                scaleFactor=1.3,  # Coarser pyramid — mouth is larger feature
                minNeighbors=20,  # Stricter voting to reduce false mouth boxes
                minSize=(45, 25)  # Minimum mouth window width×height
            )

            # Whether current frame's best mouth detection qualifies as open
            mouth_is_open = False

            # If at least one mouth candidate exists, pick the largest by area
            if len(mouths) > 0:
                # Pick mouth box with largest area (width × height)
                mx, my, mw, mh = max(mouths, key=lambda box: box[2] * box[3])
                # Height/width ratio distinguishes wide open mouth (yawn) from closed lips
                mouth_ratio = mh / float(mw)

                # Draw yellow rectangle around detected mouth on lower-face sub-image
                cv2.rectangle(
                    lower_face_color,  # Draw on lower-face sub-image (updates main frame)
                    (mx, my),  # Top-left corner of mouth box
                    (mx + mw, my + mh),  # Bottom-right corner
                    (0, 255, 255),  # Yellow BGR color
                    2  # Line thickness in pixels
                )

                # Compare ratio to threshold to classify mouth as open this frame
                if mouth_ratio >= MOUTH_HEIGHT_RATIO_THRESHOLD:
                    mouth_is_open = True

            # Temporal state machine: track open/closed streaks to detect yawn start/end
            if mouth_is_open:
                # Increment open streak; reset closed streak because mouth is open again
                yawn_open_counter += 1
                # Closed streak resets while mouth stays open
                mouth_closed_counter = 0
            else:
                # Mouth closed this frame — increment closed streak
                mouth_closed_counter += 1

                # If not in an active yawn, reset open counter (avoids stale open counts)
                if not is_yawning:
                    yawn_open_counter = 0

            # Start yawn when mouth stayed open long enough and no yawn is active yet
            if not is_yawning and yawn_open_counter >= YAWN_FRAMES_LIMIT:
                is_yawning = True
                # Count completed yawn events
                yawn_count += 1

            # End yawn when mouth stayed closed long enough after yawn was declared
            if is_yawning and mouth_closed_counter >= MOUTH_CLOSED_FRAMES_LIMIT:
                is_yawning = False
                # Clear open counter so next yawn must rebuild from zero
                yawn_open_counter = 0

            # Update on-screen state and risk color based on active yawn flag
            if is_yawning:
                yawn_state = "Yawning"
                risk = "MEDIUM RISK"
                color = (0, 0, 255)  # Red BGR for active yawn
            else:
                yawn_state = "No Yawn"
                risk = "LOW RISK"
                color = (0, 255, 0)  # Green BGR when no yawn

        # Overlay yawn state text at top of frame
        cv2.putText(
            frame,  # Target BGR image
            f"Yawn State: {yawn_state}",  # Text showing Yawning / No Yawn / No Face
            (20, 40),  # Top-left anchor position
            cv2.FONT_HERSHEY_SIMPLEX,  # Font face
            0.8,  # Font scale
            color,  # BGR color tied to risk
            2  # Stroke thickness
        )

        # Show mouth height/width ratio for tuning threshold and debugging
        cv2.putText(
            frame,
            f"Mouth Ratio: {mouth_ratio:.2f}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        # Show how many consecutive open frames have accumulated
        cv2.putText(
            frame,
            f"Open Frames: {yawn_open_counter}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        # Show how many consecutive closed frames since last open (used to end yawn)
        cv2.putText(
            frame,
            f"Closed Frames: {mouth_closed_counter}",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        # Cumulative yawn count for the session
        cv2.putText(
            frame,
            f"Yawn Count: {yawn_count}",
            (20, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),  # White for neutral counter display
            2
        )

        # Current risk tier derived from yawn state machine
        cv2.putText(
            frame,
            f"Risk Level: {risk}",
            (20, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        # Display annotated frame in a named window
        cv2.imshow("Live Yawn Detection Monitor", frame)

        # Poll keyboard; quit when 'q' is pressed (1 ms wait keeps loop responsive)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Release webcam hardware when loop exits
    camera.release()
    # Destroy all OpenCV windows created by imshow
    cv2.destroyAllWindows()


# Run main() only when executed as a script, not when imported as a module
if __name__ == "__main__":
    # Entry point when script is run directly
    main()
