
import cv2

def start_face_detection():

    print("ULTRON Vision AI Starting...")

    # Load OpenCV's face detection model
    face_model = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    if face_model.empty():
        print("ERROR: Face detection model not loaded.")
        return

    # Open MacBook camera
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Camera could not open.")
        return

    print("ULTRON CAMERA ACTIVE")
    print("Press Q to exit.")

    while True:

        success, frame = camera.read()

        if not success:
            print("Camera frame not received.")
            break

        # Convert image to grayscale
        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # Detect faces
        faces = face_model.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40)
        )

        # Draw rectangle around detected faces
        for (x, y, w, h) in faces:

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "ULTRON: FACE DETECTED",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        cv2.imshow("ULTRON - Vision AI", frame)

        # Press Q to close
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()

    print("ULTRON Vision AI Stopped.")


if __name__ == "__main__":
    start_face_detection()
