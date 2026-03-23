import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "monitoring"))

import cv2
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import threading
import datetime

from realsense_stream import (
    list_realsense_devices,
    create_realsense_pipeline,
    get_color_frame,
)

PREVIEW_WIDTH = 640
PREVIEW_HEIGHT = 360
SAVE_DIR = os.path.join(os.path.dirname(__file__), "dataset", "images")


class DualCameraApp:
    def __init__(self, root, cameras):
        """
        cameras: list of dicts with keys 'serial', 'name', 'pipeline'
        """
        self.root = root
        self.root.title("Dual RealSense – Data Collection")
        self.cameras = cameras
        self.is_running = True
        self.latest_frames = [None, None]
        self.frame_lock = threading.Lock()

        os.makedirs(SAVE_DIR, exist_ok=True)

        # Two video labels side by side
        video_frame = ttk.Frame(root)
        video_frame.pack(pady=10, padx=10)

        self.video_labels = []
        for i, cam in enumerate(cameras):
            col_frame = ttk.Frame(video_frame)
            col_frame.grid(row=0, column=i, padx=8)
            ttk.Label(col_frame, text=cam["name"], font=("Helvetica", 10, "bold")).pack()
            lbl = ttk.Label(col_frame)
            lbl.pack()
            self.video_labels.append(lbl)

        # Capture button
        button_frame = ttk.Frame(root)
        button_frame.pack(pady=10)
        self.capture_btn = ttk.Button(
            button_frame, text="Capture Both", command=self.capture_frames
        )
        self.capture_btn.grid(row=0, column=0, padx=5)

        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(root, textvariable=self.status_var).pack(pady=(0, 8))

        # Start grab thread per camera
        for i in range(len(cameras)):
            t = threading.Thread(target=self._grab_loop, args=(i,), daemon=True)
            t.start()

        # UI refresh loop
        self._refresh_ui()

        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def _grab_loop(self, index):
        """Continuously grab frames for camera `index`."""
        pipeline = self.cameras[index]["pipeline"]
        while self.is_running:
            frame = get_color_frame(pipeline)
            if frame is not None:
                with self.frame_lock:
                    self.latest_frames[index] = frame

    def _refresh_ui(self):
        """Update both preview labels from the latest grabbed frames."""
        if not self.is_running:
            return
        with self.frame_lock:
            frames = [f.copy() if f is not None else None for f in self.latest_frames]

        for i, frame in enumerate(frames):
            if frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb = cv2.resize(rgb, (PREVIEW_WIDTH, PREVIEW_HEIGHT))
                img = Image.fromarray(rgb)
                imgtk = ImageTk.PhotoImage(image=img)
                self.video_labels[i].imgtk = imgtk
                self.video_labels[i].configure(image=imgtk)

        self.root.after(30, self._refresh_ui)

    def capture_frames(self):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        saved = []
        with self.frame_lock:
            frames = [f.copy() if f is not None else None for f in self.latest_frames]

        for i, frame in enumerate(frames):
            if frame is not None:
                serial = self.cameras[i]["serial"]
                filename = os.path.join(SAVE_DIR, f"captured_{serial}_{timestamp}.jpg")
                cv2.imwrite(filename, frame)
                saved.append(filename)

        if saved:
            self.status_var.set(f"Saved {len(saved)} frame(s) at {timestamp}")
            for f in saved:
                print(f"Captured: {f}")
        else:
            self.status_var.set("No frames available to capture.")

    def on_closing(self):
        self.is_running = False
        for cam in self.cameras:
            try:
                cam["pipeline"].stop()
            except Exception:
                pass
        self.root.destroy()


def main():
    devices = list_realsense_devices()
    if len(devices) < 2:
        print(f"Found only {len(devices)} RealSense camera(s). Need at least 2.")
        return

    print(f"Found {len(devices)} RealSense cameras:")
    for d in devices:
        print(f"  - {d['name']} | Serial: {d['serial']}")

    cameras = []
    for d in devices[:2]:
        pipeline, _ = create_realsense_pipeline(serial_number=d["serial"])
        cameras.append({"name": d["name"], "serial": d["serial"], "pipeline": pipeline})

    root = tk.Tk()
    app = DualCameraApp(root, cameras)
    root.mainloop()


if __name__ == "__main__":
    main()