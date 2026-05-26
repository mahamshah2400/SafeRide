import cv2
import mediapipe as mp
import numpy as np
import subprocess
import time
from vehicle_safety import VehicleSafetyMonitor
from logger import log_event

# MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)

# Helper functions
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
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH     = [61, 13, 14, 291]

# Drowsiness thresholds
EAR_THRESHOLD    = 0.18
EAR_CONSEC_FRAMES = 15
MAR_THRESHOLD    = 0.5

ear_frame_counter = 0
last_drowsy_alert = 0
ALERT_COOLDOWN    = 3
ALERT_SOUND       = "/System/Library/Sounds/Sosumi.aiff"

safety_monitor = VehicleSafetyMonitor()

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam. Check camera permissions!")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb_frame)

    drowsy = False
    mar = 0.0

    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:
            h, w, _ = frame.shape
            landmarks = [(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark]

            # ---- Eyes ----
            left_eye  = [landmarks[i] for i in LEFT_EYE]
            right_eye = [landmarks[i] for i in RIGHT_EYE]
            ear_left  = calculate_ear(left_eye)
            ear_right = calculate_ear(right_eye)
            ear = (ear_left + ear_right) / 2.0

            if ear < EAR_THRESHOLD:
                ear_frame_counter += 1
                if ear_frame_counter >= EAR_CONSEC_FRAMES:
                    drowsy = True
            else:
                ear_frame_counter = 0

            # ---- Mouth / yawning ----
            mouth_points = [landmarks[i] for i in MOUTH]
            mar = calculate_mar(mouth_points)
            if mar > MAR_THRESHOLD:
                drowsy = True

            if drowsy:
                cv2.putText(frame, "DROWSY!", (200, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
                now = time.time()
                if now - last_drowsy_alert >= ALERT_COOLDOWN:
                    subprocess.Popen(["afplay", ALERT_SOUND])
                    last_drowsy_alert = now
                    log_event("DROWSY", ear=ear, mar=mar)

            # ---- Vehicle safety monitoring ----
            # Pass mar so the monitor can detect talking (mouth moving while looking away)
            safety_monitor.update(frame, landmarks, mar=mar)

            if not safety_monitor.is_calibrated():
                # Show calibration progress bar
                progress = safety_monitor.calibration_progress()
                bar_w = int(w * 0.4)
                filled = int(bar_w * progress)
                cv2.rectangle(frame, (30, h - 60), (30 + bar_w, h - 35), (80, 80, 80), -1)
                cv2.rectangle(frame, (30, h - 60), (30 + filled, h - 35), (0, 220, 0), -1)
                cv2.putText(frame, "Calibrating road-forward pose...",
                            (30, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 0), 2)
            else:
                rel_pitch, rel_yaw = safety_monitor.get_relative_pose()
                cv2.putText(frame, f'Rel Yaw: {rel_yaw:+.1f}', (30, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)
                cv2.putText(frame, f'Rel Pitch: {rel_pitch:+.1f}', (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)

    else:
        # ── No face detected ──────────────────────────────────────────────
        # Keep the distraction timer alive so looking away far enough to lose
        # face tracking still triggers the alert after the threshold.
        h, w = frame.shape[:2]
        safety_monitor.update_no_face()
        cv2.putText(frame, "Face not visible", (30, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 255), 2)

    # ── Alert display (runs regardless of whether face was detected) ──────────
    if safety_monitor.is_calibrated():
        vsm_alert = safety_monitor.get_alert()
        if vsm_alert:
            h, w = frame.shape[:2]
            alert_color = (0, 0, 255) if "DISTRACTED" in vsm_alert else (0, 165, 255)
            cv2.putText(frame, vsm_alert, (int(w * 0.1), int(h * 0.45)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, alert_color, 3)
            rel_pitch, rel_yaw = safety_monitor.get_relative_pose()
            log_event(vsm_alert, rel_yaw=rel_yaw, rel_pitch=rel_pitch)

    cv2.putText(frame, "Press R to recalibrate | ESC to quit",
                (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    cv2.imshow("SafeRide - Driver Monitor", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:   # ESC
        break
    elif key == ord('r') or key == ord('R'):
        safety_monitor.recalibrate()

cap.release()
cv2.destroyAllWindows()
