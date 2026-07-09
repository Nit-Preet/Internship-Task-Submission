"""
main.py — Voice Age & Emotion Detection GUI
Run: python main.py
"""

import os, sys, threading, time
import tkinter as tk
from tkinter import filedialog, messagebox
import sounddevice as sd
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.detector import VoiceDetector

BASE   = os.path.dirname(os.path.abspath(__file__))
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
    "teal":    "#94e2d5",
}

RECORD_SECONDS = 5
SAMPLE_RATE    = 22050


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Voice Age & Emotion Detection v1.0")
        self.root.geometry("650x600")
        self.root.configure(bg=C["base"])
        self.root.resizable(False, False)

        self.detector      = VoiceDetector()
        self.recording     = False
        self.recorded_path = os.path.join(OUTPUT, "recorded_voice.wav")

        self._build_ui()

    def _build_ui(self):
        # Header
        hdr = tk.Frame(self.root, bg=C["surface"], height=60)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr, text="Voice Age & Emotion Detection",
                 font=("Helvetica", 16, "bold"),
                 fg=C["teal"], bg=C["surface"]
                 ).pack(side="left", padx=20, pady=15)
        tk.Label(hdr, text="v1.0 | Librosa",
                 font=("Helvetica", 9),
                 fg=C["subtext"], bg=C["surface"]
                 ).pack(side="right", padx=20)

        body = tk.Frame(self.root, bg=C["base"])
        body.pack(fill="both", expand=True, padx=20, pady=20)

        # Instructions
        tk.Label(body,
                 text="Upload a voice note OR record live (5 seconds)\n"
                      "Note: System only processes MALE voices",
                 font=("Helvetica", 10),
                 fg=C["subtext"], bg=C["base"],
                 justify="center").pack(pady=(0, 20))

        # Buttons
        btn_row = tk.Frame(body, bg=C["base"])
        btn_row.pack(pady=10)

        tk.Button(btn_row, text="Upload Voice File",
                  bg=C["blue"], fg=C["base"],
                  font=("Helvetica", 11, "bold"),
                  width=18, height=2, relief="flat",
                  cursor="hand2",
                  command=self.upload_audio
                  ).grid(row=0, column=0, padx=8)

        self.record_btn = tk.Button(btn_row, text="Record (5s)",
                  bg=C["green"], fg=C["base"],
                  font=("Helvetica", 11, "bold"),
                  width=18, height=2, relief="flat",
                  cursor="hand2",
                  command=self.record_audio)
        self.record_btn.grid(row=0, column=1, padx=8)

        # Status
        self.status_var = tk.StringVar(value="Ready")
        tk.Label(body, textvariable=self.status_var,
                 font=("Helvetica", 10),
                 fg=C["peach"], bg=C["base"]).pack(pady=10)

        # Result panel
        self.result_frame = tk.Frame(body, bg=C["surface"],
                                     highlightbackground=C["overlay"],
                                     highlightthickness=1)
        self.result_frame.pack(fill="both", expand=True, pady=20)

        self.result_text = tk.Text(self.result_frame,
                                   bg=C["surface"], fg=C["text"],
                                   font=("Courier", 12),
                                   relief="flat", padx=20, pady=20,
                                   state="disabled", wrap="word")
        self.result_text.pack(fill="both", expand=True)

        self._show_result("Waiting for voice input...")

    def _show_result(self, text, color=None):
        self.result_text.config(state="normal")
        self.result_text.delete("1.0", "end")
        self.result_text.insert("end", text)
        if color:
            self.result_text.tag_add("colored", "1.0", "end")
            self.result_text.tag_config("colored", foreground=color)
        self.result_text.config(state="disabled")

    def upload_audio(self):
        path = filedialog.askopenfilename(
            filetypes=[("Audio", "*.wav *.mp3 *.m4a *.flac *.ogg")])
        if not path:
            return
        self.status_var.set(f"Processing: {os.path.basename(path)}")
        self.root.update()
        threading.Thread(target=self._process,
                         args=(path,), daemon=True).start()

    def record_audio(self):
        if self.recording:
            return
        self.recording = True
        self.record_btn.config(state="disabled", text="Recording...")
        threading.Thread(target=self._record_thread, daemon=True).start()

    def _record_thread(self):
        try:
            self.status_var.set(f"Recording for {RECORD_SECONDS} seconds...")
            audio = sd.rec(int(RECORD_SECONDS * SAMPLE_RATE),
                           samplerate=SAMPLE_RATE, channels=1)
            sd.wait()
            sf.write(self.recorded_path, audio, SAMPLE_RATE)
            self.status_var.set("Recording complete. Processing...")
            self._process(self.recorded_path)
        except Exception as e:
            messagebox.showerror("Recording Error", str(e))
        finally:
            self.recording = False
            self.record_btn.config(state="normal", text="Record (5s)")

    def _process(self, path):
        try:
            result = self.detector.process_audio(path)
        except Exception as e:
            self._show_result(f"Error processing audio:\n{e}", C["red"])
            self.status_var.set("Error occurred")
            return

        if result["status"] == "error":
            self._show_result(result["message"], C["yellow"])
            self.status_var.set("Audio issue")
            return

        if result["status"] == "rejected":
            self._show_result(
                f"REJECTED\n\n"
                f"{result['message']}\n\n"
                f"Detected gender: {result['gender']}",
                C["red"])
            self.status_var.set("Voice rejected — not male")
            return

        # ── Success ──
        gender    = result["gender"]
        age       = result["age"]
        is_senior = result["is_senior"]
        emotion   = result["emotion"]

        lines = [
            f"VOICE ANALYSIS COMPLETE",
            f"{'='*40}",
            f"Gender      : {gender}",
            f"Estimated Age: {age} years",
        ]

        if is_senior:
            lines.append(f"Status      : SENIOR CITIZEN (60+)")
            lines.append(f"Emotion     : {emotion}")
        else:
            lines.append(f"Status      : Regular (Under 60)")
            lines.append(f"(Emotion not detected — age below 60)")

        self._show_result("\n".join(lines), C["green"])
        self.status_var.set("Analysis complete")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()