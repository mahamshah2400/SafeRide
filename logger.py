import csv
import os
from datetime import datetime


LOG_FILE = "saferide_log.csv"
_HEADERS = ["timestamp", "alert_type", "EAR", "MAR", "yaw", "pitch"]


def _init_log():
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as f:
            csv.writer(f).writerow(_HEADERS)

_init_log()


def log_event(alert_type, ear=None, mar=None, yaw=None, pitch=None):
    """Append one alert row to the CSV log."""
    with open(LOG_FILE, "a", newline="") as f:
        csv.writer(f).writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            alert_type,
            f"{ear:.3f}"   if ear   is not None else "",
            f"{mar:.3f}"   if mar   is not None else "",
            f"{yaw:.2f}"   if yaw   is not None else "",
            f"{pitch:.2f}" if pitch is not None else "",
        ])
