import msvcrt
import time

import numpy as np
import pyttsx3
import sounddevice as sd
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000

print("Loading model (first time takes a while)...")
model = WhisperModel("small", device="cpu", compute_type="int8")
print("Ready!\n")

frames = []


def callback(indata, frame_count, time_info, status):
    frames.append(indata.copy())


def flush_keys():
    while msvcrt.kbhit():
        msvcrt.getwch()


def wait_for_enter():
    while True:
        ch = msvcrt.getwch()
        if ch in ("\r", "\n"):
            return
        if ch == "\x03":
            raise KeyboardInterrupt


def speak(text):
    print("Speaking...")
    engine = pyttsx3.init()
    engine.setProperty("rate", 170)
    engine.setProperty("volume", 1.0)
    engine.say(text)
    engine.runAndWait()
    engine.stop()


try:
    while True:
        flush_keys()
        print("Press Enter to START recording (Ctrl+C to quit)...")
        wait_for_enter()

        frames.clear()
        flush_keys()
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                            dtype="float32", callback=callback):
            start = time.time()
            print("Recording... press Enter to STOP.")
            wait_for_enter()

        print(f"Recorded {time.time() - start:.1f} seconds")

        if not frames:
            print("Nothing recorded.\n")
            continue

        audio = np.concatenate(frames, axis=0).flatten()

        print("Transcribing...")
        segments, info = model.transcribe(audio, language="en", vad_filter=True)
        text = " ".join(s.text.strip() for s in segments)

        print(f"\nYou said: {text}\n")

        if text:
            speak(text)
            flush_keys()
        else:
            print("No speech detected, nothing to speak.\n")
except KeyboardInterrupt:
    print("\nByyee!")