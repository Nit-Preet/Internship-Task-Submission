"""
utils/detector.py — Voice Age & Emotion Detection Core Engine
Logic:
  1. Detect gender from pitch — reject female voices
  2. Detect age from voice features
  3. If age > 60 → Senior + Emotion detection
  4. If age <= 60 → Only age
"""

import numpy as np
import librosa

# ──────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────
# Average fundamental frequency (pitch) ranges (Hz)
# Male voices: ~85-180 Hz | Female voices: ~165-255 Hz
MALE_PITCH_MAX = 175   # above this → likely female

EMOTIONS = ["Happy", "Sad", "Angry", "Neutral", "Fear"]


class VoiceDetector:
    def __init__(self):
        pass

    # ── Feature Extraction ────────────────────────────────
    def _extract_features(self, y, sr):
        features = {}

        # Pitch (fundamental frequency) using YIN algorithm
        try:
            f0 = librosa.yin(y, fmin=50, fmax=400, sr=sr)
            f0 = f0[f0 > 0]  # remove unvoiced frames
            features["pitch_mean"] = float(np.mean(f0)) if len(f0) else 150.0
            features["pitch_std"]  = float(np.std(f0)) if len(f0) else 0.0
        except Exception:
            features["pitch_mean"] = 150.0
            features["pitch_std"]  = 0.0

        # MFCCs (used for age/emotion cues)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        features["mfcc_mean"] = np.mean(mfcc, axis=1)
        features["mfcc_std"]  = np.std(mfcc, axis=1)

        # Energy / RMS (loudness — emotion cue)
        rms = librosa.feature.rms(y=y)
        features["rms_mean"] = float(np.mean(rms))
        features["rms_std"]  = float(np.std(rms))

        # Spectral centroid (brightness — emotion/age cue)
        cent = librosa.feature.spectral_centroid(y=y, sr=sr)
        features["centroid_mean"] = float(np.mean(cent))

        # Zero crossing rate (voice texture — age cue, older voices often "rougher")
        zcr = librosa.feature.zero_crossing_rate(y)
        features["zcr_mean"] = float(np.mean(zcr))

        # Tempo (speech rate proxy — emotion cue)
        try:
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            features["tempo"] = float(tempo)
        except Exception:
            features["tempo"] = 100.0

        return features

    # ── Gender Detection (pitch-based) ────────────────────
    def detect_gender(self, features):
        pitch = features["pitch_mean"]
        return "Male" if pitch <= MALE_PITCH_MAX else "Female"

    # ── Age Estimation (heuristic on voice features) ──────
    def detect_age(self, features):
        """
        Heuristic age estimation using:
        - Lower pitch variance + higher ZCR (rougher voice) → older
        - Spectral centroid drops with age (less brightness)
        - Pitch itself drops slightly with age in males
        """
        pitch     = features["pitch_mean"]
        pitch_std = features["pitch_std"]
        zcr       = features["zcr_mean"]
        centroid  = features["centroid_mean"]

        # Normalize indicators into an "age score" 0-100
        # Lower centroid & lower pitch variance & higher zcr => older
        age_score = 0
        age_score += max(0, (2500 - centroid) / 25)       # brightness drop
        age_score += max(0, (0.08 - zcr) * 800)            # roughness
        age_score += max(0, (25 - pitch_std) * 1.5)        # monotone voice

        # Clamp and map to age range
        age_score = min(max(age_score, 0), 100)
        estimated_age = int(15 + age_score * 0.75)         # 15 to ~90
        estimated_age = min(max(estimated_age, 10), 95)

        return estimated_age

    # ── Emotion Detection (rule-based on features) ────────
    def detect_emotion(self, features):
        rms     = features["rms_mean"]
        tempo   = features["tempo"]
        p_std   = features["pitch_std"]

        # Simple rule-based logic
        if rms > 0.06 and tempo > 120 and p_std > 30:
            return "Angry"
        elif rms > 0.05 and p_std > 25:
            return "Happy"
        elif rms < 0.02 and tempo < 90:
            return "Sad"
        elif p_std > 40:
            return "Fear"
        else:
            return "Neutral"

    # ── Main Pipeline ──────────────────────────────────────
    def process_audio(self, audio_path):
        """
        Returns dict with:
          status: 'rejected' | 'success'
          message, gender, age, is_senior, emotion
        """
        y, sr = librosa.load(audio_path, sr=None)

        # Trim silence
        y, _ = librosa.effects.trim(y, top_db=20)

        if len(y) < sr * 0.5:  # less than 0.5 sec of audio
            return {
                "status": "error",
                "message": "Audio too short or silent. Please re-record."
            }

        features = self._extract_features(y, sr)
        gender   = self.detect_gender(features)

        # ── Reject female voices ──
        if gender == "Female":
            return {
                "status": "rejected",
                "message": "Upload male voice.",
                "gender": gender
            }

        # ── Male voice — proceed ──
        age       = self.detect_age(features)
        is_senior = age > 60

        result = {
            "status":    "success",
            "gender":    gender,
            "age":       age,
            "is_senior": is_senior,
            "emotion":   None,
            "features":  features
        }

        if is_senior:
            result["emotion"] = self.detect_emotion(features)

        return result