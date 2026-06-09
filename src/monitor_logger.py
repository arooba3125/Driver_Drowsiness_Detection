# Import csv module to append structured monitor rows to a log file
import csv
# Import os for directory creation and path joining
import os
# Import time for throttling how often rows and evidence snapshots are written
import time
# Import datetime to stamp log rows and evidence filenames with human-readable timestamps
from datetime import datetime

# Import OpenCV to save JPEG evidence frames when high risk is detected
import cv2


# MonitorLogger persists periodic CSV metrics and optional high-risk evidence images
class MonitorLogger:
    # Configure output directories, cooldown between evidence saves, and open/create the CSV log
    def __init__(self, log_dir="logs", evidence_dir="evidence", evidence_cooldown_sec=3.0):
        # Directory where monitor_log.csv will be written
        self.log_dir = log_dir
        # Directory where high-risk frame/XAI JPEGs are saved
        self.evidence_dir = evidence_dir
        # Minimum seconds between evidence snapshots to avoid flooding disk during sustained alerts
        self.evidence_cooldown_sec = evidence_cooldown_sec

        # Create log directory if missing (exist_ok avoids error if already present)
        os.makedirs(self.log_dir, exist_ok=True)
        # Create evidence directory if missing
        os.makedirs(self.evidence_dir, exist_ok=True)

        # Full path to the append-only CSV log file
        self.log_path = os.path.join(self.log_dir, "monitor_log.csv")
        # Check whether file already exists so header row is written only once
        log_exists = os.path.exists(self.log_path)

        # Open log in append mode with UTF-8 encoding for international text in reasons
        self.log_file = open(self.log_path, "a", newline="", encoding="utf-8")
        # CSV writer object used by maybe_log_row
        self.csv_writer = csv.writer(self.log_file)

        # Write column header only when creating a new log file
        if not log_exists:
            self.csv_writer.writerow([
                "timestamp",  # Human-readable row time
                "eye_label", "eye_conf",  # Eye CNN output
                "yawn_label", "yawn_conf",  # Yawn CNN output
                "closed_frames", "blink_count",  # Temporal eye counters
                "risk", "reasons"  # Fused risk tier and explanation strings
            ])
            # Flush header immediately so partial crashes still leave a valid CSV header
            self.log_file.flush()

        # Timestamp of last CSV row write — used to enforce interval_sec throttling
        self.last_log_time = 0.0
        # Timestamp of last evidence save — used to enforce evidence_cooldown_sec
        self.last_evidence_time = 0.0

    # Append one CSV row if at least interval_sec has passed since the previous log entry
    def maybe_log_row(
        self,  # Instance reference
        eye_label,  # Latest eye class string (Open/Closed)
        eye_conf,  # Eye prediction confidence 0-1
        yawn_label,  # Latest yawn class string
        yawn_conf,  # Yawn prediction confidence 0-1
        closed_frames,  # Consecutive closed-eye frame count
        blink_count,  # Session blink total
        risk,  # Final fused risk tier
        reasons,  # List of explanation strings
        interval_sec=0.5  # Minimum seconds between CSV rows
    ):
        # Current Unix timestamp for throttling comparison
        now_ts = time.time()
        # Skip logging if called too soon after the last row (reduces I/O in tight video loops)
        if now_ts - self.last_log_time < interval_sec:
            return

        # Write one row with timestamp, model outputs, counters, fused risk, and joined reason strings
        self.csv_writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),  # Local timestamp column
            eye_label, f"{eye_conf:.4f}",  # Eye label + 4-decimal confidence
            yawn_label, f"{yawn_conf:.4f}",  # Yawn label + 4-decimal confidence
            closed_frames, blink_count,  # Integer counters
            risk, " | ".join(reasons)  # Risk tier and pipe-joined reason text
        ])
        # Flush so data is on disk even if the process crashes shortly after
        self.log_file.flush()
        # Update last log time so the next row respects interval_sec
        self.last_log_time = now_ts

    # Save main frame and optional XAI overlays when risk is HIGH, subject to cooldown
    def maybe_save_evidence(self, risk, frame, eye_xai_view=None, yawn_xai_view=None):
        # Current time for cooldown check
        now_ts = time.time()
        # Only persist evidence for HIGH RISK events (not medium/low)
        if risk != "HIGH RISK":
            return
        # Skip if another evidence bundle was saved too recently
        if now_ts - self.last_evidence_time < self.evidence_cooldown_sec:
            return

        # Compact timestamp string used as prefix for all files in this evidence bundle
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # Save the annotated main camera frame as JPEG
        cv2.imwrite(os.path.join(self.evidence_dir, f"{stamp}_main.jpg"), frame)

        # Optionally save eye Grad-CAM overlay if computed this frame
        if eye_xai_view is not None:
            cv2.imwrite(os.path.join(self.evidence_dir, f"{stamp}_eye_xai.jpg"), eye_xai_view)

        # Optionally save yawn Grad-CAM overlay if computed this frame
        if yawn_xai_view is not None:
            cv2.imwrite(os.path.join(self.evidence_dir, f"{stamp}_yawn_xai.jpg"), yawn_xai_view)

        # Record save time so cooldown applies before the next evidence bundle
        self.last_evidence_time = now_ts

    # Close the CSV file handle cleanly when the monitor shuts down
    def close(self):
        # Guard against double-close or closing when file was never opened
        if self.log_file and not self.log_file.closed:
            self.log_file.close()
