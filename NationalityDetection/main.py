"""
main.py — Nationality/Region + Emotion Detection GUI
Run: python main.py
"""

import os, sys, threading
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.detector import NationalityDetector

BASE   = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(BASE, "models")
OUTPUT = os.path.join(BASE, "output")
os.makedirs(OUTPUT, exist_ok=True)

CANVAS_W = 700
CANVAS_H = 420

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
        self.root.title("Nationality Detection System v1.0")
        self.root.geometry("1050x680")
        self.root.configure(bg=C["base"])
        self.root.resizable(True, True)

        self.detector    = None
        self.cap         = None
        self.running     = False
        self._last_frame = None
        self.status_var  = tk.StringVar(value="Loading models...")

        self._build_ui()
        self.root.after(200, self._load_detector)

    def _load_detector(self):
        try:
            self.detector = NationalityDetector(MODELS)
            self.status_var.set("Models loaded - ready")
        except Exception as e:
            messagebox.showerror("Error", f"Could not load models.\n\n{e}")
            self.root.destroy()

    def _build_ui(self):
        hdr = tk.Frame(self.root, bg=C["surface"], height=50)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr, text="Nationality Detection System",
                 font=("Helvetica", 15, "bold"),
                 fg=C["peach"], bg=C["surface"]
                 ).pack(side="left", padx=20, pady=10)
        tk.Label(hdr, text="v1.0 | OpenCV DNN (Region Proxy)",
                 font=("Helvetica", 9),
                 fg=C["subtext"], bg=C["surface"]
                 ).pack(side="right", padx=20)

        body = tk.Frame(self.root, bg=C["base"])
        body.pack(fill="both", expand=True, padx=10, pady=8)

        left  = tk.Frame(body, bg=C["base"])
        left.pack(side="left", fill="both", expand=True)
        right = tk.Frame(body, bg=C["base"], width=280)
        right.pack(side="right", fill="y", padx=(10, 0))
        right.pack_propagate(False)

        # Canvas (image preview)
        cf = tk.Frame(left, bg=C["surface"],
                      width=CANVAS_W, height=CANVAS_H)
        cf.pack()
        cf.pack_propagate(False)
        self.canvas = tk.Label(cf, bg=C["surface"],
                               text="No image - Upload Image to begin",
                               fg=C["subtext"], font=("Helvetica", 12))
        self.canvas.place(relwidth=1, relheight=1)

        # Buttons
        btn_row = tk.Frame(left, bg=C["base"])
        btn_row.pack(pady=8)
        for i, (text, bg, cmd) in enumerate([
            ("Upload Image", C["mauve"], self.upload_image),
            ("Webcam",       C["green"], self.start_webcam),
            ("Stop",         C["red"],   self.stop),
            ("Save Frame",   C["peach"], self.save_frame),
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

        # Output section (right panel)
        tk.Label(right, text="Output Section",
                 font=("Helvetica", 12, "bold"),
                 fg=C["yellow"], bg=C["base"]).pack(pady=(4, 8))

        self.output_text = tk.Text(right, bg=C["surface"],
                                   fg=C["text"],
                                   font=("Courier", 10),
                                   width=34, height=28,
                                   relief="flat", state="disabled",
                                   wrap="word")
        self.output_text.pack(padx=4, fill="both", expand=True)

        self._update_output([])

    def _update_output(self, results):
        self.output_text.config(state="normal")
        self.output_text.delete("1.0", "end")
        if not results:
            self.output_text.insert("end", "No faces detected yet.\n")
        for i, r in enumerate(results, 1):
            self.output_text.insert("end",
                f"Person {i}\n"
                f"  Region  : {r['region']}\n"
                f"  Emotion : {r['emotion']}\n")
            if r["age"]:
                self.output_text.insert("end", f"  Age     : {r['age']}\n")
            if r["dress_color"]:
                self.output_text.insert("end",
                    f"  Dress   : {r['dress_color']}\n")
            self.output_text.insert("end",
                f"  Conf    : {r['conf']:.0%}\n{'-'*30}\n")
        self.output_text.config(state="disabled")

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
        if not self.detector:
            messagebox.showwarning("Wait", "Model still loading!")
            return
        result, results = self.detector.process_frame(frame)
        self._last_frame = result
        self._show(result)
        self._update_output(results)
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
            result, results = self.detector.process_frame(frame)
            self._last_frame = result
            self._show(result)
            self._update_output(results)
            threading.Event().wait(0.08)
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
        from datetime import datetime
        path = os.path.join(OUTPUT,
               f"frame_{datetime.now().strftime('%H%M%S')}.jpg")
        cv2.imwrite(path, self._last_frame)
        messagebox.showinfo("Saved", f"Saved:\n{path}")

    def stop(self):
        self.running = False


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()