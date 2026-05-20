import threading
import time
import winsound


class AlarmController:
    def __init__(self):
        self._active = False
        self._thread = None
        self._lock = threading.Lock()

    def _beep_loop(self):
        while self._active:
            winsound.Beep(2200, 350)  # frequency, duration(ms)
            time.sleep(0.15)

    def start(self):
        with self._lock:
            if self._active:
                return
            self._active = True
            self._thread = threading.Thread(target=self._beep_loop, daemon=True)
            self._thread.start()

    def stop(self):
        with self._lock:
            self._active = False

    def is_active(self):
        return self._active