import cv2

def find_working_cameras(max_index=10):
    working_cams = []

    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)  # wichtig für Windows!

        if not cap.isOpened():
            cap.release()
            continue

        ret, frame = cap.read()

        if ret and frame is not None:
            print(f"Kamera {i} funktioniert")
            working_cams.append(i)
        else:
            print(f"Kamera {i} liefert keine Frames")

        cap.release()

    return working_cams


def stream_cameras(camera_indices):
    caps = [cv2.VideoCapture(i, cv2.CAP_DSHOW) for i in camera_indices]

    while True:
        for i, cap in enumerate(caps):
            ret, frame = cap.read()

            if not ret or frame is None:
                continue  # skip statt crash

            cv2.imshow(f"Kamera {camera_indices[i]}", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    for cap in caps:
        cap.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    cams = find_working_cameras(10)

    if not cams:
        print("Keine funktionierenden Kameras gefunden.")
    else:
        print(f"Verwendbare Kameras: {cams}")
        stream_cameras(cams)