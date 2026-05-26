"""
SafeRide — Multi-threaded Driver Safety Monitor
================================================
Thread layout:
  CameraThread   → captures frames from webcam            → frame_queue
  AnalysisThread → MediaPipe face-mesh + EAR/MAR/pose     → result_queue
  AlertThread    → manages alert state, plays audio        → (reads result_queue)
  LoggerThread   → async CSV writer                        → log_queue
  Main thread    → display loop (OpenCV imshow)

Queues are bounded (maxsize=2) so slow consumers automatically apply
back-pressure and we never build up stale frames.
"""

import cv2
import mediapipe as mp
import numpy as np
import subprocess
import threading
import queue
import time
import csv
import os
from datetime import datetime
from collections import deque

from vehicle_safety import VehicleSafetyMonitor

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
LEFT_EYE           = [33, 160, 158, 133, 153, 144]
RIGHT_EYE          = [362, 385, 387, 263, 373, 380]
MOUTH              = [61, 13, 14, 291]
EAR_THRESHOLD      = 0.18
EAR_CONSEC_FRAMES  = 15
MAR_THRESHOLD      = 0.5
ALERT_COOLDOWN     = 3          # seconds between repeated audio alerts
ALERT_SOUND        = "/System/Library/Sounds/Sosumi.aiff"
LOG_FILE           = "saferide_log.csv"

# Sentinel that tells worker threads to shut down
_STOP = object()


# ──────────────────────────────────────────────
# Shared State  (protected by a Lock)
# ──────────────────────────────────────────────
class SharedState:
    """Holds the latest annotated frame and status flags for the display loop."""

    def __init__(self):
        self._lock   = threading.Lock()
        self.frame   = None          # latest annotated BGR frame
        self.running = True          # set False to stop everything

    def set_frame(self, frame):
        with self._lock:
            self.frame = frame

    def get_frame(self):
        with self._lock:
            return self.frame

    def stop(self):
        with self._lock:
            self.running = False

    def is_running(self):
        with self._lock:
            return self.running


# ──────────────────────────────────────────────
# Helper functions (stateless, safe to call from any thread)
# ──────────────────────────────────────────────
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


# ══════════════════════════════════════════════
# Thread 1 — Camera Capture
# ══════════════════════════════════════════════
class CameraThread(threading.Thread):
    """
    Reads frames from the webcam at the camera's native rate and places
    them on frame_queue.  Uses a bounded queue (maxsize=2) so the analysis
    thread always gets a recent frame; older frames are dropped automatically.
    """

    def __init__(self, frame_queue: queue.Queue, state: SharedState):
        super().__init__(name="CameraThread", daemon=True)
        self.frame_queue = frame_queue
        self.state       = state
        self.cap         = None

    def run(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("[CameraThread] ERROR: Cannot open webcam.")
            self.state.stop()
            return

        print("[CameraThread] Started — capturing frames.")
        while self.state.is_running():
            ret, frame = self.cap.read()
            if not ret:
                print("[CameraThread] Frame grab failed — stopping.")
                self.state.stop()
                break

            frame = cv2.flip(frame, 1)

            # Non-blocking put: if queue is full, discard the oldest frame
            # so we never block the camera hardware.
            try:
                self.frame_queue.put_nowait(frame)
            except queue.Full:
                try:
                    self.frame_queue.get_nowait()   # drop stale frame
                except queue.Empty:
                    pass
                self.frame_queue.put_nowait(frame)

        self.cap.release()
        self.frame_queue.put(_STOP)   # signal downstream threads
        print("[CameraThread] Stopped.")


# ══════════════════════════════════════════════
# Thread 2 — Face Analysis
# ══════════════════════════════════════════════
class AnalysisThread(threading.Thread):
    """
    Reads raw frames from frame_queue, runs MediaPipe face-mesh, computes
    EAR / MAR / head-pose, then puts an annotated frame + metrics dict onto
    result_queue for the AlertThread.
    """

    def __init__(self, frame_queue: queue.Queue, result_queue: queue.Queue,
                 state: SharedState):
        super().__init__(name="AnalysisThread", daemon=True)
        self.frame_queue  = frame_queue
        self.result_queue = result_queue
        self.state        = state

        # MediaPipe is NOT thread-safe across instances — each thread creates its own.
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True
        )
        self._ear_counter = 0

    def run(self):
        print("[AnalysisThread] Started — processing frames.")
        while True:
            try:
                item = self.frame_queue.get(timeout=1)
            except queue.Empty:
                if not self.state.is_running():
                    break
                continue

            if item is _STOP:
                self.result_queue.put(_STOP)
                break

            frame    = item
            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result   = self._face_mesh.process(rgb)
            h, w, _  = frame.shape

            metrics  = {"ear": None, "mar": None, "landmarks": None,
                        "face_found": False, "drowsy": False}

            if result.multi_face_landmarks:
                for face_landmarks in result.multi_face_landmarks:
                    lm = [(int(p.x * w), int(p.y * h))
                          for p in face_landmarks.landmark]

                    left_eye    = [lm[i] for i in LEFT_EYE]
                    right_eye   = [lm[i] for i in RIGHT_EYE]
                    mouth_pts   = [lm[i] for i in MOUTH]

                    ear = (calculate_ear(left_eye) + calculate_ear(right_eye)) / 2.0
                    mar = calculate_mar(mouth_pts)

                    if ear < EAR_THRESHOLD:
                        self._ear_counter += 1
                    else:
                        self._ear_counter = 0

                    drowsy = (self._ear_counter >= EAR_CONSEC_FRAMES) or (mar > MAR_THRESHOLD)

                    metrics.update({
                        "ear": ear, "mar": mar, "landmarks": lm,
                        "face_found": True, "drowsy": drowsy,
                        "frame_shape": (h, w),
                    })

            try:
                self.result_queue.put_nowait((frame, metrics))
            except queue.Full:
                try:
                    self.result_queue.get_nowait()
                except queue.Empty:
                    pass
                self.result_queue.put_nowait((frame, metrics))

        print("[AnalysisThread] Stopped.")


# ══════════════════════════════════════════════
# Thread 3 — Alert Manager
# ══════════════════════════════════════════════
class AlertThread(threading.Thread):
    """
    Reads (frame, metrics) pairs from result_queue.
    Maintains the VehicleSafetyMonitor, decides when to fire alerts,
    annotates frames, and forwards them to SharedState for display.
    Drowsiness / distraction events are sent to log_queue.
    """

    def __init__(self, result_queue: queue.Queue, log_queue: queue.Queue,
                 state: SharedState):
        super().__init__(name="AlertThread", daemon=True)
        self.result_queue = result_queue
        self.log_queue    = log_queue
        self.state        = state

        self._vsm              = VehicleSafetyMonitor()
        self._last_drowsy_alert = 0

    def run(self):
        print("[AlertThread] Started — monitoring for alerts.")
        while True:
            try:
                item = self.result_queue.get(timeout=1)
            except queue.Empty:
                if not self.state.is_running():
                    break
                continue

            if item is _STOP:
                break

            frame, metrics = item
            annotated = self._annotate(frame, metrics)
            self.state.set_frame(annotated)

        print("[AlertThread] Stopped.")

    def _annotate(self, frame, metrics):
        frame = frame.copy()
        h, w  = frame.shape[:2]

        if metrics["face_found"]:
            lm  = metrics["landmarks"]
            ear = metrics["ear"]
            mar = metrics["mar"]

            # Drowsiness overlay
            if metrics["drowsy"]:
                cv2.putText(frame, "DROWSY!", (int(w * 0.3), 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
                now = time.time()
                if now - self._last_drowsy_alert >= ALERT_COOLDOWN:
                    subprocess.Popen(["afplay", ALERT_SOUND])
                    self._last_drowsy_alert = now
                    self.log_queue.put(("DROWSY", ear, mar, None, None))

            # EAR / MAR readout
            cv2.putText(frame, f"EAR: {ear:.2f}  MAR: {mar:.2f}",
                        (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Vehicle Safety Monitor
            self._vsm.update(frame, lm, mar=mar)

            if not self._vsm.is_calibrated():
                prog  = self._vsm.calibration_progress()
                bar_w = int(w * 0.4)
                filled = int(bar_w * prog)
                cv2.rectangle(frame, (30, h - 60), (30 + bar_w, h - 35), (80, 80, 80), -1)
                cv2.rectangle(frame, (30, h - 60), (30 + filled, h - 35), (0, 220, 0), -1)
                cv2.putText(frame, "Calibrating road-forward pose...",
                            (30, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
            else:
                rel_pitch, rel_yaw = self._vsm.get_relative_pose()
                cv2.putText(frame, f"Rel Yaw: {rel_yaw:+.1f}",
                            (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 200, 0), 2)
                cv2.putText(frame, f"Rel Pitch: {rel_pitch:+.1f}",
                            (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 200, 0), 2)

        else:
            self._vsm.update_no_face()
            cv2.putText(frame, "Face not visible", (30, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 255), 2)

        # VSM alert
        if self._vsm.is_calibrated():
            vsm_alert = self._vsm.get_alert()
            if vsm_alert:
                color = (0, 0, 255) if "DISTRACTED" in vsm_alert else (0, 165, 255)
                cv2.putText(frame, vsm_alert, (int(w * 0.1), int(h * 0.45)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 3)
                rel_pitch, rel_yaw = self._vsm.get_relative_pose()
                self.log_queue.put((vsm_alert, None, None, rel_yaw, rel_pitch))

        cv2.putText(frame, "Press R to recalibrate | ESC to quit",
                    (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        # Thread status banner
        active = threading.active_count()
        cv2.putText(frame, f"Active threads: {active}",
                    (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)

        return frame

    def recalibrate(self):
        self._vsm.recalibrate()


# ══════════════════════════════════════════════
# Thread 4 — Async CSV Logger
# ══════════════════════════════════════════════
class LoggerThread(threading.Thread):
    """
    Writes log events to CSV without blocking the analysis pipeline.
    Receives tuples of (alert_type, ear, mar, yaw, pitch) via log_queue.
    """

    _HEADERS = ["timestamp", "alert_type", "EAR", "MAR", "yaw", "pitch"]

    def __init__(self, log_queue: queue.Queue, state: SharedState):
        super().__init__(name="LoggerThread", daemon=True)
        self.log_queue = log_queue
        self.state     = state
        self._init_file()

    def _init_file(self):
        if not os.path.exists(LOG_FILE):
            with open(LOG_FILE, "w", newline="") as f:
                csv.writer(f).writerow(self._HEADERS)

    def run(self):
        print("[LoggerThread] Started — async CSV logging.")
        while True:
            try:
                item = self.log_queue.get(timeout=1)
            except queue.Empty:
                if not self.state.is_running():
                    break
                continue

            if item is _STOP:
                break

            alert_type, ear, mar, yaw, pitch = item
            with open(LOG_FILE, "a", newline="") as f:
                csv.writer(f).writerow([
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    alert_type,
                    f"{ear:.3f}"   if ear   is not None else "",
                    f"{mar:.3f}"   if mar   is not None else "",
                    f"{yaw:.2f}"   if yaw   is not None else "",
                    f"{pitch:.2f}" if pitch is not None else "",
                ])

        print("[LoggerThread] Stopped.")


# ══════════════════════════════════════════════
# Main — Display loop (runs on main thread)
# ══════════════════════════════════════════════
def main():
    state        = SharedState()
    frame_queue  = queue.Queue(maxsize=2)
    result_queue = queue.Queue(maxsize=2)
    log_queue    = queue.Queue()

    camera_thread   = CameraThread(frame_queue, state)
    analysis_thread = AnalysisThread(frame_queue, result_queue, state)
    alert_thread    = AlertThread(result_queue, log_queue, state)
    logger_thread   = LoggerThread(log_queue, state)

    threads = [camera_thread, analysis_thread, alert_thread, logger_thread]

    print("=" * 55)
    print("  SafeRide — Multi-threaded Driver Safety Monitor")
    print("=" * 55)
    for t in threads:
        t.start()
        print(f"  [+] {t.name} started  (id={t.ident})")
    print("=" * 55)

    # Display loop on main thread (OpenCV requires imshow on the main thread)
    while state.is_running():
        frame = state.get_frame()
        if frame is not None:
            cv2.imshow("SafeRide — Multi-threaded", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:          # ESC → quit
            state.stop()
        elif key in (ord('r'), ord('R')):
            alert_thread.recalibrate()

    # Graceful shutdown
    state.stop()
    log_queue.put(_STOP)

    for t in threads:
        t.join(timeout=4)
        print(f"  [-] {t.name} joined.")

    cv2.destroyAllWindows()
    print("SafeRide shutdown complete.")


if __name__ == "__main__":
    main()
