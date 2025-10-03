import sounddevice as sd
import soundfile as sf
import os

# Create folder if it doesn't exist
os.makedirs("wake_bro", exist_ok=True)

FS = 16000          # Sample rate
DURATION = 1.5      # Duration in seconds (you can increase slightly if needed)
FILENAME = "wake_bro/wake_sample.wav"

print("Recording wake word: say 'hey bro' clearly...")
rec = sd.rec(int(FS * DURATION), samplerate=FS, channels=1, dtype='float32')
sd.wait()
sf.write(FILENAME, rec, FS)
print(f"Wake word sample saved as: {FILENAME}")
