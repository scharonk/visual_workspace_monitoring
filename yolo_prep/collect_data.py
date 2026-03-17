import cv2
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import threading
import datetime

class WebcamApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Webcam Live Stream")
        # self.root.geometry("800x600")
        
        self.cap = cv2.VideoCapture(0)
        self.is_running = True
        
        # Video label
        self.video_label = ttk.Label(root)
        self.video_label.pack(pady=10)
        
        # Button frame
        button_frame = ttk.Frame(root)
        button_frame.pack(pady=10)
        
        self.capture_btn = ttk.Button(button_frame, text="Capture", command=self.capture_frame)
        self.capture_btn.grid(row=0, column=0, padx=5)
        
        # Removed Start and Stop buttons
        
        # Start video thread
        self.video_thread = threading.Thread(target=self.update_frame, daemon=True)
        self.video_thread.start()
        
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
    
    def update_frame(self):
        while self.is_running:
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (640, 480))
                
                img = Image.fromarray(frame)
                imgtk = ImageTk.PhotoImage(image=img)
                
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)
    
    def capture_frame(self):
        ret, frame = self.cap.read()
        if ret:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"dataset/images/captured_frame_{timestamp}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Frame captured as '{filename}'")
    
    # Removed start_stream and stop_stream methods
    
    def on_closing(self):
        self.is_running = False
        self.cap.release()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = WebcamApp(root)
    root.mainloop()