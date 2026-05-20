import cv2

backends = {
    "ANY": cv2.CAP_ANY,
    "MSMF": cv2.CAP_MSMF,
    "DSHOW": cv2.CAP_DSHOW
}

for backend_name, backend in backends.items():
    print(f"\nTesting backend: {backend_name}")

    for index in range(5):
        camera = cv2.VideoCapture(index, backend)

        if camera.isOpened():
            ret, frame = camera.read()

            if ret:
                print(f"Camera working: backend={backend_name}, index={index}")
                print("Frame shape:", frame.shape)
                camera.release()
                exit()
            else:
                print(f"Opened but cannot read: backend={backend_name}, index={index}")
        else:
            print(f"No camera: backend={backend_name}, index={index}")

        camera.release()

print("\nNo working camera found.")

