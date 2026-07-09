# -*- coding: utf-8 -*-
import os, sys, threading
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.detector import SignDetector, is_allowed_time

BASE       = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model", "sign_model.pkl")
OUTPUT     = os.path.join(BASE, "output")
os.makedirs(OUTPUT, exist_ok=True)

CANVAS_W = 760
CANVAS_H = 430

C = {
    "base":    "#1e1e2e",
    "surface": "#313244",
    "overlay": "#45475a",
    "text":    "#cdd6f4",
    "subtext": "#a6adc8",
    "blue":    "#89b4fa",
    "green":   "#a6e3a1",
    "red":     "#f38ba8",
    "yellow":  "#f9e2af",
    "mauve":   "#cba6f7",
    "peach":   "#fab387",
    "teal":    "#94e2d5",
}


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Sign Language Detection System v1.0")
        self.root.geometry("1050x680")
        self.root.configure(bg=C["base"])
        self.root.resizable(True, True)

        self.detector    = None
        self.cap         = None
        self.running     = False
        self._last_frame = None
        self.status_var  = tk.StringVar(value="Loading...")
        self.sign_var    = tk.StringVar(value="---")
        self.conf_var    = tk.StringVar(value="---")
        self.time_var    = tk.StringVar(value="---")

        self._build_ui()
        self.root.after(200, self._load_detector)
        self._update_clock()

    def _load_detector(self):
        try:
            self.detector = SignDetector(MODEL_PATH)
            if self.detector.clf:
                self.status_var.set("Models loaded - ready")
            else:
                self.status_var.set(
                    "No model found - run train.py first!")
        except Exception as e:
            self.status_var.set(f"Error: {e}")

    def _update_clock(self):
        now     = datetime.now().strftime("%H:%M:%S")
        allowed = is_allowed_time()
        status  = "Active" if allowed else "Inactive (6PM-10PM only)"
        self.time_var.set(f"{now}  |  {status}")
        self.root.after(1000, self._update_clock)

    def _build_ui(self):
        # Header
        hdr = tk.Frame(self.root, bg=C["surface"], height=50)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr,
                 text="Sign Language Detection System",
                 font=("Helvetica", 15, "bold"),
                 fg=C["teal"], bg=C["surface"]
                 ).pack(side="left", padx=20, pady=10)
        tk.Label(hdr, text="v1.0 | MediaPipe + RandomForest",
                 font=("Helvetica", 9),
                 fg=C["subtext"], bg=C["surface"]
                 ).pack(side="right", padx=20)

        # Body
        body = tk.Frame(self.root, bg=C["base"])
        body.pack(fill="both", expand=True, padx=10, pady=8)

        left  = tk.Frame(body, bg=C["base"])
        left.pack(side="left", fill="both", expand=True)
        right = tk.Frame(body, bg=C["base"], width=240)
        right.pack(side="right", fill="y", padx=(10, 0))
        right.pack_propagate(False)

        # Canvas
        cf = tk.Frame(left, bg=C["surface"],
                      width=CANVAS_W, height=CANVAS_H)
        cf.pack()
        cf.pack_propagate(False)
        self.canvas = tk.Label(cf, bg=C["surface"],
                               text="No feed - Upload Image or use Webcam",
                               fg=C["subtext"],
                               font=("Helvetica", 12))
        self.canvas.place(relwidth=1, relheight=1)

        # Buttons
        btn_row = tk.Frame(left, bg=C["base"])
        btn_row.pack(pady=8)
        for i, (text, bg, cmd) in enumerate([
            ("Upload Image", C["mauve"],  self.upload_image),
            ("Webcam",       C["green"],  self.start_webcam),
            ("Stop",         C["red"],    self.stop),
            ("Save Frame",   C["peach"],  self.save_frame),
        ]):
            tk.Button(btn_row, text=text, bg=bg,
                      fg=C["base"],
                      font=("Helvetica", 10, "bold"),
                      width=14, height=1,
                      relief="flat", cursor="hand2",
                      command=cmd
                      ).grid(row=0, column=i, padx=4)

        tk.Label(left, textvariable=self.status_var,
                 font=("Helvetica", 9),
                 fg=C["subtext"], bg=C["base"]).pack(pady=2)

        # Right panel
        tk.Label(right, text="Detection Result",
                 font=("Helvetica", 11, "bold"),
                 fg=C["yellow"], bg=C["base"]).pack(pady=(4, 8))

        for label, var, color in [
            ("Detected Sign", self.sign_var, C["teal"]),
            ("Confidence",    self.conf_var, C["green"]),
        ]:
            f = tk.Frame(right, bg=C["surface"],
                         highlightbackground=C["overlay"],
                         highlightthickness=1)
            f.pack(fill="x", pady=4, padx=4)
            tk.Label(f, text=label, font=("Helvetica", 8),
                     fg=C["subtext"], bg=C["surface"]
                     ).pack(anchor="w", padx=8, pady=(4, 0))
            tk.Label(f, textvariable=var,
                     font=("Helvetica", 20, "bold"),
                     fg=color, bg=C["surface"]
                     ).pack(anchor="w", padx=8, pady=(0, 6))

        # Clock
        tk.Label(right, text="Time Status",
                 font=("Helvetica", 10, "bold"),
                 fg=C["yellow"], bg=C["base"]).pack(pady=(14, 4))
        tk.Label(right, textvariable=self.time_var,
                 font=("Helvetica", 8),
                 fg=C["peach"], bg=C["base"],
                 wraplength=220).pack(padx=8)

        # Signs list
        tk.Label(right, text="Known Signs",
                 font=("Helvetica", 10, "bold"),
                 fg=C["yellow"], bg=C["base"]).pack(pady=(14, 4))
        for sign in ["Hello", "Thank You", "Yes", "No", "I Love You"]:
            tk.Label(right, text=f"  {sign}",
                     font=("Helvetica", 9),
                     fg=C["text"], bg=C["base"]
                     ).pack(anchor="w", padx=8)

    def upload_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if not path:
            return
        self.stop()
        frame = cv2.imread(path)
        if frame is None:
            messagebox.showerror("Error", "Could not read image!")
            return
        result, pred, conf = self.detector.process_frame(frame)
        self._last_frame   = result
        self._show(result)
        self.sign_var.set(pred if pred else "---")
        self.conf_var.set(f"{conf:.0%}" if conf else "---")
        self.status_var.set(f"Done: {os.path.basename(path)}")

    def start_webcam(self):
        self.stop()
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open webcam!")
            return
        self.running = True
        self.status_var.set("Webcam live...")
        threading.Thread(target=self._play, daemon=True).start()

    def _play(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break
            result, pred, conf = self.detector.process_frame(frame)
            self._last_frame   = result
            self._show(result)
            if pred:
                self.sign_var.set(pred)
                self.conf_var.set(f"{conf:.0%}")
            threading.Event().wait(0.05)
        if self.cap:
            self.cap.release()

    def _show(self, frame):
        disp = cv2.resize(frame, (CANVAS_W, CANVAS_H))
        img  = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        img  = ImageTk.PhotoImage(Image.fromarray(img))
        self.canvas.configure(image=img, text="")
        self.canvas.image = img

    def save_frame(self):
        if self._last_frame is None:
            messagebox.showinfo("Nothing", "No frame to save!")
            return
        path = os.path.join(OUTPUT,
               f"sign_{datetime.now().strftime('%H%M%S')}.jpg")
        cv2.imwrite(path, self._last_frame)
        messagebox.showinfo("Saved", f"Saved:\n{path}")

    def stop(self):
        self.running = False


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()