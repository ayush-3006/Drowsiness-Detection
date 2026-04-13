import cv2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import FaceLandmarker
import mediapipe as mp

# Create a FaceLandmarker object.
base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
options = vision.FaceLandmarkerOptions(base_options=base_options,
                                       output_face_blendshapes=True,
                                       output_facial_transformation_matrixes=True,
                                       num_faces=1)
detector = vision.FaceLandmarker.create_from_options(options)

# 2. Access the Webcam
cap = cv2.VideoCapture(0)

print("Press 'q' to quit the camera test.")

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        continue

    # 3. Flip the image horizontally for a selfie-view display
    # Convert the BGR image to RGB for Mediapipe
    image = cv2.flip(image, 1)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Create MP Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
    
    # 4. Process the image and find faces
    detection_result = detector.detect(mp_image)

    # 5. Draw the face mesh landmarks
    if detection_result.face_landmarks:
        for face_landmarks in detection_result.face_landmarks:
            for landmark in face_landmarks:
                x = int(landmark.x * image.shape[1])
                y = int(landmark.y * image.shape[0])
                cv2.circle(image, (x, y), 1, (0, 255, 0), -1)

    # Display the resulting frame
    cv2.imshow('Camera Test - Face Mesh', image)
    
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()