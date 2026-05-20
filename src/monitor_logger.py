import csv
import os
import time
from datetime import datetime

import cv2


class MonitorLogger:
    def __init__(self, log_dir="logs", evidence_dir="evidence", evidence_cooldown_sec=3.0):
        self.log_dir = log_dir
        self.evidence_dir = evidence_dir
        self.evidence_cooldown_sec = evidence_cooldown_sec

        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.evidence_dir, exist_ok=True)

        self.log_path = os.path.join(self.log_dir, "monitor_log.csv")
        log_exists = os.path.exists(self.log_path)

        self.log_file = open(self.log_path, "a", newline="", encoding="utf-8")
        self.csv_writer = csv.writer(self.log_file)

        if not log_exists:
            self.csv_writer.writerow([
                "timestamp",
                "eye_label", "eye_conf",
                "yawn_label", "yawn_conf",
                "closed_frames", "blink_count",
                "risk", "reasons"
            ])
            self.log_file.flush()

        self.last_log_time = 0.0
        self.last_evidence_time = 0.0

    def maybe_log_row(
        self,
        eye_label,
        eye_conf,
        yawn_label,
        yawn_conf,
        closed_frames,
        blink_count,
        risk,
        reasons,
        interval_sec=0.5
    ):
        now_ts = time.time()
        if now_ts - self.last_log_time < interval_sec:
            return

        self.csv_writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            eye_label, f"{eye_conf:.4f}",
            yawn_label, f"{yawn_conf:.4f}",
            closed_frames, blink_count,
            risk, " | ".join(reasons)
        ])
        self.log_file.flush()
        self.last_log_time = now_ts

    def maybe_save_evidence(self, risk, frame, eye_xai_view=None, yawn_xai_view=None):
        now_ts = time.time()
        if risk != "HIGH RISK":
            return
        if now_ts - self.last_evidence_time < self.evidence_cooldown_sec:
            return

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(os.path.join(self.evidence_dir, f"{stamp}_main.jpg"), frame)

        if eye_xai_view is not None:
            cv2.imwrite(os.path.join(self.evidence_dir, f"{stamp}_eye_xai.jpg"), eye_xai_view)

        if yawn_xai_view is not None:
            cv2.imwrite(os.path.join(self.evidence_dir, f"{stamp}_yawn_xai.jpg"), yawn_xai_view)

        self.last_evidence_time = now_ts

    def close(self):
        if self.log_file and not self.log_file.closed:
            self.log_file.close()