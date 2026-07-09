"""
main.py — Hair Gender Detection | Desktop GUI
Run: python main.py
"""

import os, sys, threading
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.detector import HairGenderDetector

BASE   = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(BASE, "models")
OUTPUT = os.path.join(BASE, "output")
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
    "pink":    "#f5c2e7",
}


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Hair & Gender Detection System v1.0")
        self.root.geometry("1050x680")
        self.root.configure(bg=C["base"])
        self.root.resizable(True, True)

        self.detector   = None
        self.cap        = None
        self.running    = False
        self._last_frame = None
        self.status_var  = tk.StringVar(value="⏳ Loading models...")

        self._build_ui()
        self.root.after(200, self._load_detector)

    def _load_detector(self):
        try:
            self.detector = HairGenderDetector(MODELS)
            self.status_var.set("✅ Models loaded — ready")
        except Exception as e:
            messagebox.showerror("Error", f"Could not load models.\n\n{e}")
            self.root.destroy()

    def _build_ui(self):
        # Header
        hdr = tk.Frame(self.root, bg=C["surface"], height=50)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr, text="💇 Hair & Gender Detection System",
                 font=("Helvetica", 15, "bold"),
                 fg=C["mauve"], bg=C["surface"]
                 ).pack(side="left", padx=20, pady=10)
        tk.Label(hdr, text="v1.0 | OpenCV DNN",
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
                               text="No feed — Upload Image/Video or Webcam",
                               fg=C["subtext"], font=("Helvetica", 12))
        self.canvas.place(relwidth=1, relheight=1)

        # Buttons
        btn_row = tk.Frame(left, bg=C["base"])
        btn_row.pack(pady=8)
        for i, (text, bg, cmd) in enumerate([
            ("🖼️ Upload Image", C["mauve"],  self.upload_image),
            ("📁 Upload Video", C["blue"],   self.upload_video),
            ("📷 Webcam",       C["green"],  self.start_webcam),
            ("⏹ Stop",         C["red"],    self.stop),
            ("💾 Save Frame",   C["peach"],  self.save_frame),
        ]):
            tk.Button(btn_row, text=text, bg=bg,
                      fg=C["base"],
                      font=("Helvetica", 10, "bold"),
                      width=13, height=1,
                      relief="flat", cursor="hand2",
                      command=cmd
                      ).grid(row=0, column=i, padx=4)

        tk.Label(left, textvariable=self.status_var,
                 font=("Helvetica", 9),
                 fg=C["subtext"], bg=C["base"]).pack(pady=2)

        # Right panel
        tk.Label(right, text="📊 Detection Info",
                 font=("Helvetica", 11, "bold"),
                 fg=C["yellow"], bg=C["base"]).pack(pady=(4, 8))

        self._info_text = tk.Text(right, bg=C["surface"],
                                  fg=C["text"],
                                  font=("Courier", 9),
                                  width=28, height=20,
                                  relief="flat", state="disabled")
        self._info_text.pack(padx=4, fill="x")

        # Legend
        tk.Label(right, text="🎨 Box Legend",
                 font=("Helvetica", 10, "bold"),
                 fg=C["yellow"], bg=C["base"]).pack(pady=(12, 4))
        for text, color in [
            ("💜 Pink/Purple = Age 20-30", C["pink"]),
            ("🟢 Green = Outside 20-30",   C["green"]),
        ]:
            tk.Label(right, text=text, font=("Helvetica", 9),
                     fg=color, bg=C["base"]
                     ).pack(anchor="w", padx=8)

    def _update_info(self, results):
        self._info_text.config(state="normal")
        self._info_text.delete("1.0", "end")
        if not results:
            self._info_text.insert("end", "No faces detected")
        for i, r in enumerate(results, 1):
            self._info_text.insert("end",
                f"Person {i}\n"
                f"  Gender : {r['gender']}\n"
                f"  Age    : {r['age']}\n"
                f"  Hair   : {r['hair']}\n"
                f"  Method : {r['method']}\n"
                f"  20-30? : {'Yes' if r['in_range'] else 'No'}\n"
                f"  Conf   : {r['conf']:.0%}\n"
                f"{'─'*26}\n")
        self._info_text.config(state="disabled")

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
        self._update_info(results)
        self.status_var.set(f"✅ {os.path.basename(path)}")

    def upload_video(self):
        path = filedialog.askopenfilename(
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv")])
        if not path:
            return
        self.stop()
        self.cap     = cv2.VideoCapture(path)
        self.running = True
        self.status_var.set(f"▶ {os.path.basename(path)}")
        threading.Thread(target=self._play, daemon=True).start()

    def start_webcam(self):
        self.stop()
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open webcam!")
            return
        self.running = True
        self.status_var.set("📷 Webcam live...")
        threading.Thread(target=self._play, daemon=True).start()

    def _play(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                self.status_var.set("⏹ Stream ended")
                break
            if not self.detector:
                continue
            result, results = self.detector.process_frame(frame)
            self._last_frame = result
            self._show(result)
            self._update_info(results)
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
        messagebox.showinfo("Saved", f"Saved to:\n{path}")

    def stop(self):
        self.running = False


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()