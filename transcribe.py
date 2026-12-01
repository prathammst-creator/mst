from faster_whisper import WhisperModel

# "small" is a good start on CPU. Use "base" if it's too slow.
model = WhisperModel("small", device="cpu", compute_type="int8")

segments, info = model.transcribe("C:\\Users\\Maste\\OneDrive\\Documents\\Voice Agent\\harvard.wav")

print("Detected language:", info.language)
text = " ".join(segment.text for segment in segments)
print(text)
