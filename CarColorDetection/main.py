"""
main.py — Car Color Detection | Desktop GUI
Run: python main.py
"""

import os, sys, threading
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.detector import CarColorDetector

BASE   = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(BASE, "output")
os.makedirs(OUTPUT, exist_ok=True)

CANVAS_W = 760
CANVAS_H = 430

# ── Colour palette ────────────────────────────────────────────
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
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Car Color Detection System  v1.0")
        self.root.geometry("1050x680")
        self.root.configure(bg=C["base"])
        self.root.resizable(True, True)

        self.detector = None
        self.cap      = None
        self.running  = False
        self.status_var = tk.StringVar(value="⏳  Loading YOLO model…")

        self._build_ui()
        self.root.after(200, self._load_detector)

    # ── Load model ────────────────────────────────────────────
    def _load_detector(self):
        try:
            self.detector = CarColorDetector()
            self.status_var.set("✅  YOLOv8 loaded — ready")
        except Exception as e:
            messagebox.showerror("Model Error",
                f"Could not load YOLO model.\n\n{e}")
            self.root.destroy()

    # ── Build UI ──────────────────────────────────────────────
    def _build_ui(self):
        # Header
        hdr = tk.Frame(self.root, bg=C["surface"], height=50)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr,
                 text="🚗  Car Color Detection System",
                 font=("Helvetica", 15, "bold"),
                 fg=C["blue"], bg=C["surface"]
                 ).pack(side="left", padx=20, pady=10)
        tk.Label(hdr, text="v1.0  |  YOLOv8",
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
        canvas_frame = tk.Frame(left, bg=C["surface"],
                                width=CANVAS_W, height=CANVAS_H)
        canvas_frame.pack()
        canvas_frame.pack_propagate(False)

        self.canvas = tk.Label(canvas_frame, bg=C["surface"],
                               text="No feed — Upload Image/Video or use Webcam",
                               fg=C["subtext"],
                               font=("Helvetica", 12))
        self.canvas.place(relwidth=1, relheight=1)

        # Buttons
        btn_row = tk.Frame(left, bg=C["base"])
        btn_row.pack(pady=8)

        buttons = [
            ("🖼️  Upload Image", C["mauve"],  self.upload_image),
            ("📁  Upload Video", C["blue"],   self.upload_video),
            ("📷  Webcam",       C["green"],  self.start_webcam),
            ("⏹  Stop",         C["red"],    self.stop),
            ("💾  Save Frame",   C["peach"],  self.save_frame),
        ]
        for i, (text, bg, cmd) in enumerate(buttons):
            tk.Button(btn_row, text=text, bg=bg,
                      fg=C["base"],
                      font=("Helvetica", 10, "bold"),
                      width=13, height=1,
                      relief="flat", cursor="hand2",
                      command=cmd
                      ).grid(row=0, column=i, padx=4)

        # Status
        tk.Label(left, textvariable=self.status_var,
                 font=("Helvetica", 9),
                 fg=C["subtext"], bg=C["base"]).pack(pady=2)

        # ── Right panel ──
        tk.Label(right, text="📈  Live Statistics",
                 font=("Helvetica", 11, "bold"),
                 fg=C["yellow"], bg=C["base"]).pack(pady=(4, 6))

        self._stat_vars = {}
        stat_defs = [
            ("FPS",          "fps",          C["green"]),
            ("Total Cars",   "total_cars",   C["blue"]),
            ("🔵 Blue Cars", "blue_cars",    C["red"]),    # red box = blue car
            ("Other Cars",   "other_cars",   C["mauve"]),
            ("People",       "total_people", C["teal"]),
        ]
        for label, key, color in stat_defs:
            f = tk.Frame(right, bg=C["surface"],
                         highlightbackground=C["overlay"],
                         highlightthickness=1)
            f.pack(fill="x", pady=3, padx=4)
            tk.Label(f, text=label, font=("Helvetica", 8),
                     fg=C["subtext"], bg=C["surface"]
                     ).pack(anchor="w", padx=8, pady=(4, 0))
            v = tk.StringVar(value="—")
            self._stat_vars[key] = v
            tk.Label(f, textvariable=v,
                     font=("Helvetica", 17, "bold"),
                     fg=color, bg=C["surface"]
                     ).pack(anchor="w", padx=8, pady=(0, 4))

        # Color legend
        tk.Label(right, text="🎨  Box Legend",
                 font=("Helvetica", 10, "bold"),
                 fg=C["yellow"], bg=C["base"]).pack(pady=(12, 4))

        for text, color in [
            ("🔴 Red box = Blue car",    C["red"]),
            ("🔵 Blue box = Other cars", C["blue"]),
            ("🟢 Green box = Person",    C["green"]),
        ]:
            tk.Label(right, text=text,
                     font=("Helvetica", 9),
                     fg=color, bg=C["base"]
                     ).pack(anchor="w", padx=8)

        # Keep last frame for saving
        self._last_frame = None

    # ── Upload Image ──────────────────────────────────────────
    def upload_image(self):
        path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not path:
            return
        self.stop()
        frame = cv2.imread(path)
        if frame is None:
            messagebox.showerror("Error", "Could not read image!")
            return
        if self.detector is None:
            messagebox.showwarning("Wait", "Model still loading, try again!")
            return
        result = self.detector.process_frame(frame)
        self._last_frame = result
        self._show_frame(result)
        self._update_stats()
        self.status_var.set(f"✅  {os.path.basename(path)}")

    # ── Upload Video ──────────────────────────────────────────
    def upload_video(self):
        path = filedialog.askopenfilename(
            title="Select Video",
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv")])
        if not path:
            return
        self.stop()
        self.cap     = cv2.VideoCapture(path)
        self.running = True
        self.status_var.set(f"▶  {os.path.basename(path)}")
        threading.Thread(target=self._play, daemon=True).start()

    # ── Webcam ────────────────────────────────────────────────
    def start_webcam(self):
        self.stop()
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Webcam Error", "Cannot open webcam!")
            return
        self.running = True
        self.status_var.set("📷  Webcam live…")
        threading.Thread(target=self._play, daemon=True).start()

    # ── Playback loop ─────────────────────────────────────────
    def _play(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                self.status_var.set("⏹  Stream ended")
                break
            if self.detector is None:
                continue
            result = self.detector.process_frame(frame)
            self._last_frame = result
            self._show_frame(result)
            self._update_stats()
            threading.Event().wait(0.06)   # ~16 FPS cap
        if self.cap:
            self.cap.release()

    # ── Display frame ─────────────────────────────────────────
    def _show_frame(self, frame):
        disp = cv2.resize(frame, (CANVAS_W, CANVAS_H))
        img  = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        img  = ImageTk.PhotoImage(Image.fromarray(img))
        self.canvas.configure(image=img, text="")
        self.canvas.image = img

    # ── Update stats panel ────────────────────────────────────
    def _update_stats(self):
        if not self.detector:
            return
        s = self.detector.stats
        self._stat_vars["fps"].set(str(s["fps"]))
        self._stat_vars["total_cars"].set(str(s["total_cars"]))
        self._stat_vars["blue_cars"].set(str(s["blue_cars"]))
        self._stat_vars["other_cars"].set(str(s["other_cars"]))
        self._stat_vars["total_people"].set(str(s["total_people"]))

    # ── Save current frame ────────────────────────────────────
    def save_frame(self):
        if self._last_frame is None:
            messagebox.showinfo("Nothing to save",
                                "No frame detected yet!")
            return
        from datetime import datetime
        fname = f"output/frame_{datetime.now().strftime('%H%M%S')}.jpg"
        path  = os.path.join(BASE, fname)
        cv2.imwrite(path, self._last_frame)
        messagebox.showinfo("Saved", f"Frame saved to:\n{path}")

    # ── Stop ──────────────────────────────────────────────────
    def stop(self):
        self.running = False


# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()