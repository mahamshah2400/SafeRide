import cv2
import mediapipe as mp
import numpy as np
import tkinter as tk
from tkinter import messagebox

# MediaPipe setup (same as before)
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
mp_drawing = mp.solutions.drawing_utils

# EAR/MAR functions (same as fixed code)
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

# Landmark indices
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61, 13, 14, 291]

EAR_THRESHOLD = 0.18
MAR_THRESHOLD = 0.5
EAR_CONSEC_FRAMES = 15

def start_camera():
    cap = cv2.VideoCapture(0)
    frame_counter = 0

    if not cap.isOpened():
        messagebox.showerror("Error", "Cannot open webcam!")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb_frame)
        drowsy = False

        if result.multi_face_landmarks:
            for face_landmarks in result.multi_face_landmarks:
                h, w, _ = frame.shape
                landmarks = [(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark]
                left_eye = [landmarks[i] for i in LEFT_EYE]
                right_eye = [landmarks[i] for i in RIGHT_EYE]
                mouth_points = [landmarks[i] for i in MOUTH]

                ear = (calculate_ear(left_eye) + calculate_ear(right_eye)) / 2
                mar = calculate_mar(mouth_points)

                if ear < EAR_THRESHOLD:
                    frame_counter += 1
                    if frame_counter > EAR_CONSEC_FRAMES:
                        drowsy = True
                else:
                    frame_counter = 0

                if mar > MAR_THRESHOLD:
                    drowsy = True

                cv2.putText(frame, f'EAR:{ear:.2f}  MAR:{mar:.2f}', (30, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                if drowsy:
                    cv2.putText(frame, "DROWSY!", (180, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)

        cv2.imshow("SafeRide Drowsiness Detection", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

# Tkinter UI
root = tk.Tk()
root.title("SafeRide - Driver Drowsiness Detector")
root.geometry("400x200")
root.configure(bg="#f7f7f7")

title = tk.Label(root, text="SafeRide Drowsiness Detection", font=("Helvetica", 16, "bold"), bg="#f7f7f7")
title.pack(pady=20)

btn = tk.Button(root, text="Start Camera", font=("Helvetica", 14), bg="#0078D7", fg="grey",
                command=start_camera)
btn.pack(pady=40)

root.mainloop()
