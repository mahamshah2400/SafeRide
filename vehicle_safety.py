import cv2
import numpy as np
import subprocess
import time
from collections import deque

# 3D reference face model points (generic, in mm) for head pose via solvePnP
_MODEL_POINTS = np.array([
    (0.0,    0.0,    0.0),      # Nose tip           — landmark 1
    (0.0,  -330.0,  -65.0),     # Chin               — landmark 152
    (-225.0, 170.0, -135.0),    # Left eye corner    — landmark 263
    (225.0,  170.0, -135.0),    # Right eye corner   — landmark 33
    (-150.0, -150.0, -125.0),   # Left mouth corner  — landmark 287
    (150.0,  -150.0, -125.0),   # Right mouth corner — landmark 57
], dtype=np.float64)

_LANDMARK_IDS = [1, 152, 263, 33, 287, 57]

ALERT_SOUND = "/System/Library/Sounds/Funk.aiff"


class VehicleSafetyMonitor:
    """
    Monitors driver attention relative to road-forward direction.

    Camera placement doesn't matter — the system auto-calibrates the
    driver's "looking at road" pose during the first ~1.5 seconds and
    measures all subsequent deviations from that baseline.

    Distraction logic:
      - Brief glances (< distraction_time seconds) are normal driving and ignored.
      - Sustained gaze away from road (>= distraction_time seconds) fires DISTRACTED.
      - If driver is also talking while looking away, the threshold is reduced by 35%.
      - Sustained downward pitch (>= phone_time seconds) fires PHONE/DEVICE DETECTED.
    """

    def __init__(self,
                 yaw_threshold=35,
                 pitch_down_threshold=20,
                 pitch_up_threshold=25,
                 brief_glance_tolerance=1.8,
                 distraction_time=3.5,
                 phone_time=2.5,
                 alert_cooldown=5):

        self.yaw_threshold = yaw_threshold            # degrees left/right from road-forward
        self.pitch_down_threshold = pitch_down_threshold  # degrees down → phone in lap
        self.pitch_up_threshold = pitch_up_threshold  # degrees up → looking away upward
        self.brief_glance_tolerance = brief_glance_tolerance  # seconds: normal mirror/turn check
        self.distraction_time = distraction_time      # seconds sustained → distraction alert
        self.phone_time = phone_time                  # seconds sustained downward → phone alert
        self.alert_cooldown = alert_cooldown

        # Calibration: average driver's road-forward pose from first ~1.5 s
        self._baseline_yaw = 0.0
        self._baseline_pitch = 0.0
        self._calibrated = False
        self._calib_buffer = []
        self._calib_frames_needed = 45  # ~1.5 s at 30 fps

        # Talking detection: track recent MAR values
        # High variance + moderate mean → mouth is opening/closing → driver is talking
        self._mar_history = deque(maxlen=30)  # ~1 s of frames

        # Off-road gaze timer
        self._off_road_start = None

        # Phone/device gaze timer
        self._phone_start = None

        # Remembers whether the face was last seen pitched downward.
        # Used by update_no_face() so the phone timer survives face-tracking loss.
        self._last_face_was_down = False

        # Alert state
        self._last_alert_time = 0
        self._alert = None

        # Current pose (degrees, relative to camera frame)
        self.pitch = 0.0
        self.yaw = 0.0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def recalibrate(self):
        """Reset baseline so the system re-learns road-forward on next frames."""
        self._calibrated = False
        self._calib_buffer = []

    def is_calibrated(self):
        return self._calibrated

    def calibration_progress(self):
        """Returns 0.0 – 1.0 indicating how far through calibration we are."""
        if self._calibrated:
            return 1.0
        return len(self._calib_buffer) / self._calib_frames_needed

    def update_no_face(self):
        """
        Call every frame when MediaPipe finds NO face.

        A missing face means the driver has turned their head far enough for
        tracking to fail — this is itself a strong distraction signal.

        Phone detection logic when face is missing:
          - If the face was last seen pitched downward (_last_face_was_down),
            start or continue the phone timer — the driver almost certainly
            looked down at a device and the face simply left the frame.
          - If the face disappeared laterally (not downward), only the
            off-road distraction timer runs; phone timer is left alone.
        """
        self._alert = None

        if not self._calibrated:
            return

        now = time.time()

        # ---- Off-road / distraction timer ----
        if self._off_road_start is None:
            self._off_road_start = now
        else:
            if now - self._off_road_start >= self.distraction_time:
                self._alert = "DISTRACTED!"
                self._play_alert()

        # ---- Phone timer ----
        # Start timer if face was last seen looking down, OR keep it running
        # if it was already started (face disappeared mid-downward gaze).
        if self._last_face_was_down or self._phone_start is not None:
            if self._phone_start is None:
                self._phone_start = now
            elif now - self._phone_start >= self.phone_time:
                self._alert = "PHONE/DEVICE DETECTED!"
                self._play_alert()

    def update(self, frame, landmarks, mar=0.0):
        """
        Call once per frame when a face is detected.

        Parameters
        ----------
        frame     : current BGR frame (used for camera matrix estimation)
        landmarks : list of (x, y) pixel tuples for all 468 MediaPipe landmarks
        mar       : mouth aspect ratio from the drowsiness detector (for talking detection)
        """
        self._alert = None
        h, w = frame.shape[:2]

        image_points = np.array(
            [landmarks[i] for i in _LANDMARK_IDS], dtype=np.float64
        )

        focal_length = w
        camera_matrix = np.array([
            [focal_length, 0, w / 2],
            [0, focal_length, h / 2],
            [0, 0, 1]
        ], dtype=np.float64)

        success, rotation_vec, _ = cv2.solvePnP(
            _MODEL_POINTS, image_points, camera_matrix,
            np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not success:
            return

        rotation_mat, _ = cv2.Rodrigues(rotation_vec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_mat)
        self.yaw, self.pitch, _ = angles   # RQDecomp3x3 returns (rx=yaw, ry=pitch, rz=roll)

        # ---- Auto-calibration phase ----
        if not self._calibrated:
            self._calib_buffer.append((self.pitch, self.yaw))
            if len(self._calib_buffer) >= self._calib_frames_needed:
                pitches, yaws = zip(*self._calib_buffer)
                self._baseline_pitch = float(np.mean(pitches))
                self._baseline_yaw = float(np.mean(yaws))
                self._calibrated = True
            return  # no alerts during calibration

        # ---- Relative pose from road-forward baseline ----
        rel_yaw = self.yaw - self._baseline_yaw
        rel_pitch = self.pitch - self._baseline_pitch

        now = time.time()
        talking = self._detect_talking(mar)

        # ---- Phone / device detection (looking down into lap or at a device) ----
        # Looking DOWN makes rel_pitch positive in this setup (chin toward chest).
        # _last_face_was_down uses a softer threshold (half of full threshold) so
        # the flag is set early — before the face fully leaves the camera frame.
        looking_down = rel_pitch > self.pitch_down_threshold
        self._last_face_was_down = rel_pitch > (self.pitch_down_threshold * 0.5)
        if looking_down:
            if self._phone_start is None:
                self._phone_start = now
            elif now - self._phone_start >= self.phone_time:
                self._alert = "PHONE/DEVICE DETECTED!"
                self._play_alert()
        else:
            self._phone_start = None

        # ---- Lateral distraction detection ----
        # Looking UP makes rel_pitch negative in this setup.
        laterally_away = (
            abs(rel_yaw) > self.yaw_threshold or
            rel_pitch < -self.pitch_up_threshold
        )

        if laterally_away:
            if self._off_road_start is None:
                self._off_road_start = now
            else:
                away_time = now - self._off_road_start
                # Reduce threshold when driver is also talking — combined
                # distraction (talking + looking away) is more dangerous.
                threshold = (
                    self.distraction_time * 0.65 if talking
                    else self.distraction_time
                )
                if away_time >= threshold and self._alert is None:
                    label = "DISTRACTED - TALKING!" if talking else "DISTRACTED!"
                    self._alert = label
                    self._play_alert()
        else:
            self._off_road_start = None

    def get_alert(self):
        """Returns alert string when triggered, otherwise None."""
        return self._alert

    def get_pose(self):
        """Returns (pitch, yaw) in degrees (absolute camera-frame values)."""
        return self.pitch, self.yaw

    def get_relative_pose(self):
        """Returns (rel_pitch, rel_yaw) relative to road-forward baseline."""
        return (
            self.pitch - self._baseline_pitch,
            self.yaw - self._baseline_yaw,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _detect_talking(self, mar):
        """
        Talking signature: MAR fluctuates repeatedly (mouth opening and closing).
        A single sustained MAR spike is a yawn, not talking.
        """
        self._mar_history.append(mar)
        if len(self._mar_history) < 15:
            return False
        arr = np.array(self._mar_history)
        # High std = mouth is actively moving; moderate mean rules out a resting face
        return float(np.std(arr)) > 0.045 and float(np.mean(arr)) > 0.12

    def _play_alert(self):
        now = time.time()
        if now - self._last_alert_time >= self.alert_cooldown:
            subprocess.Popen(["afplay", ALERT_SOUND])
            self._last_alert_time = now
