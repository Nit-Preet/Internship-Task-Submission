"""
main.py  —  Senior Citizen Detection  |  Desktop GUI (Tkinter)
Run:  python main.py
"""

import os, sys, threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.detector import SeniorDetector

BASE   = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(BASE, "models")
OUTPUT = os.path.join(BASE, "output")
os.makedirs(OUTPUT, exist_ok=True)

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
}

CANVAS_W = 760
CANVAS_H = 430


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Senior Citizen Detection System  v2.0")
        self.root.geometry("1050x680")
        self.root.configure(bg=C["base"])
        self.root.resizable(True, True)

        self.detector = None
        self.cap      = None
        self.running  = False
        self.status_var = tk.StringVar(value="⏳  Loading models…")

        self._build_ui()
        self.root.after(100, self._load_detector)

    def _load_detector(self):
        try:
            self.detector = SeniorDetector(MODELS, OUTPUT)
            self.status_var.set("✅  Models loaded — ready")
        except Exception as e:
            messagebox.showerror("Model Error",
                f"Could not load models.\n\n{e}\n\n"
                "Make sure all model files are in the models/ folder.")
            self.root.destroy()

    def _build_ui(self):
        # ── Header
        hdr = tk.Frame(self.root, bg=C["surface"], height=50)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr, text="🏥  Senior Citizen Detection System",
                 font=("Helvetica", 15, "bold"),
                 fg=C["blue"], bg=C["surface"]
                 ).pack(side="left", padx=20, pady=10)
        tk.Label(hdr, text="v2.0  |  OpenCV DNN",
                 font=("Helvetica", 9),
                 fg=C["subtext"], bg=C["surface"]
                 ).pack(side="right", padx=20)

        # ── Main body
        body = tk.Frame(self.root, bg=C["base"])
        body.pack(fill="both", expand=True, padx=10, pady=8)

        # Left side
        left = tk.Frame(body, bg=C["base"])
        left.pack(side="left", fill="both", expand=True)

        # Right side
        right = tk.Frame(body, bg=C["base"], width=240)
        right.pack(side="right", fill="y", padx=(10, 0))
        right.pack_propagate(False)

        # ── Canvas (FIXED pixel size using a frame wrapper)
        canvas_frame = tk.Frame(left, bg=C["surface"],
                                width=CANVAS_W, height=CANVAS_H)
        canvas_frame.pack()
        canvas_frame.pack_propagate(False)

        self.canvas = tk.Label(canvas_frame, bg=C["surface"],
                               text="No feed — press Webcam or Upload Video",
                               fg=C["subtext"],
                               font=("Helvetica", 12))
        self.canvas.place(relwidth=1, relheight=1)

        # ── Buttons
        btn_row = tk.Frame(left, bg=C["base"])
        btn_row.pack(pady=8)

        buttons = [
            ("📁  Upload Video", C["blue"],  self.upload_video),
            ("📷  Webcam",       C["green"], self.start_webcam),
            ("⏹  Stop",         C["red"],   self.stop),
            ("📊  View Log",     C["peach"], self.view_log),
            ("💾  Export Excel", C["mauve"], self.export_excel),
        ]
        for i, (text, bg, cmd) in enumerate(buttons):
            tk.Button(btn_row, text=text, bg=bg,
                      fg=C["base"],
                      font=("Helvetica", 10, "bold"),
                      width=13, height=1,
                      relief="flat", cursor="hand2",
                      command=cmd
                      ).grid(row=0, column=i, padx=4)

        # ── Status
        tk.Label(left, textvariable=self.status_var,
                 font=("Helvetica", 9), fg=C["subtext"],
                 bg=C["base"]).pack(pady=2)

        # ── Right panel stats
        tk.Label(right, text="📈  Live Statistics",
                 font=("Helvetica", 11, "bold"),
                 fg=C["yellow"], bg=C["base"]).pack(pady=(4, 6))

        self._stat_vars = {}
        for label, key, color in [
            ("FPS",             "fps",              C["green"]),
            ("Faces Processed", "total_faces",      C["blue"]),
            ("Seniors Logged",  "seniors_detected", C["red"]),
            ("Frames",          "frame_count",      C["subtext"]),
        ]:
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

        tk.Label(right, text="📸  Recent Snapshots",
                 font=("Helvetica", 10, "bold"),
                 fg=C["yellow"], bg=C["base"]).pack(pady=(10, 4))
        self.snap_frame = tk.Frame(right, bg=C["base"])
        self.snap_frame.pack(fill="x")
        self._snap_labels = []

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

    def start_webcam(self):
        self.stop()
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Webcam Error", "Cannot open webcam!")
            return
        self.running = True
        self.status_var.set("📷  Webcam live…")
        threading.Thread(target=self._play, daemon=True).start()

    def _play(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                self.status_var.set("⏹  Stream ended")
                break
            frame = self.detector.process_frame(frame)
            disp  = cv2.resize(frame, (CANVAS_W, CANVAS_H))
            img   = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            img   = ImageTk.PhotoImage(Image.fromarray(img))
            self.canvas.configure(image=img, text="")
            self.canvas.image = img
            self._update_stats()
            threading.Event().wait(0.10)
        if self.cap:
            self.cap.release()

    def _update_stats(self):
        if not self.detector:
            return
        s = self.detector.stats
        self._stat_vars["fps"].set(str(s["fps"]))
        self._stat_vars["total_faces"].set(str(s["total_faces"]))
        self._stat_vars["seniors_detected"].set(str(s["seniors_detected"]))
        self._stat_vars["frame_count"].set(str(s["frame_count"]))
        self._refresh_snapshots()

    def _refresh_snapshots(self):
        snap_dir = os.path.join(OUTPUT, "snapshots")
        if not os.path.isdir(snap_dir):
            return
        files = sorted(os.listdir(snap_dir), reverse=True)[:3]
        for lbl in self._snap_labels:
            lbl.destroy()
        self._snap_labels = []
        for fn in files:
            fp = os.path.join(snap_dir, fn)
            try:
                img    = Image.open(fp).resize((68, 68))
                tk_img = ImageTk.PhotoImage(img)
                lbl    = tk.Label(self.snap_frame, image=tk_img,
                                  bg=C["base"])
                lbl.image = tk_img
                lbl.pack(side="left", padx=2)
                self._snap_labels.append(lbl)
            except Exception:
                pass

    def stop(self):
        self.running = False

    def view_log(self):
        if not self.detector:
            return
        df = self.detector.logger.get_dataframe()
        if df.empty:
            messagebox.showinfo("Log", "No senior citizens logged yet.")
            return
        win = tk.Toplevel(self.root)
        win.title("Senior Citizen Log")
        win.geometry("780x400")
        win.configure(bg=C["base"])

        style = ttk.Style(win)
        style.theme_use("clam")
        style.configure("Treeview",
                        background=C["surface"],
                        foreground=C["text"],
                        fieldbackground=C["surface"],
                        rowheight=26)
        style.configure("Treeview.Heading",
                        background=C["overlay"],
                        foreground=C["yellow"],
                        font=("Helvetica", 10, "bold"))

        tree = ttk.Treeview(win, columns=list(df.columns),
                            show="headings", height=12)
        widths = {"ID": 40, "Age Range": 90, "Age Value": 70,
                  "Gender": 70, "Confidence": 80,
                  "Time of Visit": 160, "Snapshot": 120}
        for col in df.columns:
            tree.heading(col, text=col)
            tree.column(col, width=widths.get(col, 100), anchor="center")
        for _, row in df.iterrows():
            tree.insert("", "end", values=list(row))

        sb = ttk.Scrollbar(win, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.pack(side="left", fill="both", expand=True, padx=10, pady=10)
        sb.pack(side="right", fill="y", pady=10)

        tk.Label(win, text=f"Total seniors logged: {len(df)}",
                 font=("Helvetica", 10, "bold"),
                 fg=C["red"], bg=C["base"]).pack(pady=(0, 6))

    def export_excel(self):
        if not self.detector:
            return
        path = self.detector.logger.export_excel()
        if path:
            messagebox.showinfo("Exported", f"Excel file saved:\n{path}")
        else:
            messagebox.showinfo("Nothing to export", "No log data yet.")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
