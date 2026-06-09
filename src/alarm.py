# Import threading so the alarm can beep in a background thread without blocking the main monitor loop
import threading
# Import time so the beep loop can pause briefly between consecutive beeps
import time
# Import winsound for Windows-native audible beeps (frequency + duration in milliseconds)
import winsound


# AlarmController wraps a daemon thread that repeatedly beeps while an alarm is active
class AlarmController:  # Public API: start(), stop(), is_active()
    # Initialize internal state: inactive alarm, no thread yet, and a lock for thread-safe start/stop
    def __init__(self):  # Called once when AlarmController() is constructed
        # Flag read by the beep loop; False means stop beeping
        self._active = False
        # Reference to the background thread object (None until alarm starts)
        self._thread = None
        # Mutex protecting _active and _thread from race conditions between start/stop and the loop
        self._lock = threading.Lock()

    # Internal loop executed on a background thread; runs only while _active is True
    def _beep_loop(self):  # Target function for threading.Thread — not called directly
        # Keep beeping until stop() clears _active
        while self._active:
            # Play a 2200 Hz tone for 350 ms — high pitch, short burst, easy to notice while driving
            winsound.Beep(2200, 350)  # frequency, duration(ms)
            # Short pause between beeps so the alarm pulses rather than sounding like one continuous tone
            time.sleep(0.15)

    # Start the alarm if it is not already running; safe to call repeatedly
    def start(self):  # Called by monitor when sustained HIGH RISK detected
        # Acquire lock so start/stop cannot interleave unsafely
        with self._lock:
            # If already active, do nothing — avoids spawning duplicate beep threads
            if self._active:
                return
            # Mark alarm as active before starting thread so the loop begins beeping immediately
            self._active = True
            # Create daemon thread so it exits automatically when the main program ends
            self._thread = threading.Thread(target=self._beep_loop, daemon=True)
            # Launch the beep loop on the background thread
            self._thread.start()

    # Stop the alarm by clearing the active flag; the loop will exit on its next iteration
    def stop(self):  # Called when risk drops or on program shutdown
        # Serialize stop with start under the same lock
        with self._lock:
            # Setting False tells _beep_loop to exit its while loop after the current beep/sleep
            self._active = False

    # Expose whether the alarm is currently sounding (used by monitors for UI or logic if needed)
    def is_active(self):  # Optional status query — not used in current monitors
        # Return current active flag (read without lock — acceptable for a simple boolean status check)
        return self._active
