from flask import Flask, Response
import cv2
import mediapipe as mp
import numpy as np

app = Flask(__name__)

# MediaPipe setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
mp_drawing = mp.solutions.drawing_utils

def euclidean_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def calculate_ear(eye_points):
    A = euclidean_distance(eye_points[1], eye_points[5])
    B = euclidean_distance(eye_points[2], eye_points[4])
    C = euclidean_distance(eye_points[0], eye_points[3])
    return (A + B) / (2.0 * C)

def calculate_mar(mouth_points):
    A = euclidean_distance(mouth_points[1], mouth_points[2])
    B = euclidean_distance(mouth_points[0], mouth_points[3])
    return A / B

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61, 13, 14, 291]

EAR_THRESHOLD = 0.18
EAR_CONSEC_FRAMES = 15
MAR_THRESHOLD = 0.5

cap = cv2.VideoCapture(0)
ear_frame_counter = 0

def generate_frames():
    global ear_frame_counter

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)

        drowsy = False

        if result.multi_face_landmarks:
            for face_landmarks in result.multi_face_landmarks:
                h, w, _ = frame.shape
                landmarks = [(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark]

                left_eye = [landmarks[i] for i in LEFT_EYE]
                right_eye = [landmarks[i] for i in RIGHT_EYE]

                ear = (calculate_ear(left_eye) + calculate_ear(right_eye)) / 2

                if ear < EAR_THRESHOLD:
                    ear_frame_counter += 1
                    if ear_frame_counter >= EAR_CONSEC_FRAMES:
                        drowsy = True
                else:
                    ear_frame_counter = 0

                mouth = [landmarks[i] for i in MOUTH]
                mar = calculate_mar(mouth)

                if mar > MAR_THRESHOLD:
                    drowsy = True

                # Draw UI
                cv2.putText(frame, f'EAR: {ear:.2f}', (30, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                cv2.putText(frame, f'MAR: {mar:.2f}', (30, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                if drowsy:
                    cv2.putText(frame, "DROWSY!", (200, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)

        # Encode frame for web streaming
        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def home():
    return "Drowsiness Detection Running"

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5002, debug=True)