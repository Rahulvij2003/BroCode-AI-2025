import sounddevice as sd
import numpy as np
import librosa
import tensorflow as tf
import subprocess
import soundfile as sf
from scipy.spatial.distance import cosine
import os

# -----------------------------
# Load your main command model
# -----------------------------
model = tf.keras.models.load_model("keyword_model.h5")
TARGET_WORDS = ["on", "off"]
COMMAND_MAPPING = {"on": "notepad.exe", "off": "calc.exe"}
CONF_THRESHOLD = 0.5  # adjust if needed

# -----------------------------
# Audio settings
# -----------------------------
FS = 16000
CHUNK_DURATION = 0.5  # seconds for each chunk
CHUNK_SIZE = int(FS * CHUNK_DURATION)

# -----------------------------
# Wake word settings
# -----------------------------
WAKE_DIR = "wake_bro"
WAKE_SAMPLE_PATH = os.path.join(WAKE_DIR, "wake_sample.wav")  # record this first

# Ensure wake word sample exists
if not os.path.exists(WAKE_SAMPLE_PATH):
    raise FileNotFoundError(f"Wake word sample not found: {WAKE_SAMPLE_PATH}")

# MFCC settings
N_MFCC = 40
MAX_FRAMES = 32

# Function to make MFCCs with padding/truncating
def make_mfcc(y, sr=FS):
    # Trim/pad audio to 1 second
    MAX_LEN = sr
    if len(y) > MAX_LEN:
        y = y[:MAX_LEN]
    else:
        y = np.pad(y, (0, MAX_LEN - len(y)))

    y = y / np.max(np.abs(y) + 1e-6)  # normalize safely
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC).T

    # Pad/truncate frames
    if mfcc.shape[0] > MAX_FRAMES:
        mfcc = mfcc[:MAX_FRAMES, :]
    else:
        pad = np.zeros((MAX_FRAMES - mfcc.shape[0], mfcc.shape[1]))
        mfcc = np.vstack([mfcc, pad])
    return mfcc

# Load wake word MFCC
wake_y, _ = librosa.load(WAKE_SAMPLE_PATH, sr=FS)
wake_mfcc = make_mfcc(wake_y)

# -----------------------------
# Command recording
# -----------------------------
def record_command():
    print("Recording command...")
    rec = sd.rec(int(FS*1), samplerate=FS, channels=1, dtype='float32')
    sd.wait()
    features = make_mfcc(rec.flatten())[np.newaxis,...,np.newaxis]
    pred = model.predict(features)[0]
    idx = pred.argmax()
    conf = pred[idx]
    word = TARGET_WORDS[idx]
    print(f"Predicted command: {word} | Confidence: {conf:.2f}")
    if conf > CONF_THRESHOLD:
        print(f"Executing: {COMMAND_MAPPING[word]}")
        subprocess.Popen([COMMAND_MAPPING[word]])
    else:
        print("Low confidence — command ignored")

# -----------------------------
# Continuous listening callback
# -----------------------------
buffer = np.zeros(0, dtype=np.float32)

def audio_callback(indata, frames, time, status):
    global buffer
    buffer = np.concatenate((buffer, indata.flatten()))
    
    while len(buffer) >= FS:  # 1 second window
        chunk = buffer[:FS]
        buffer = buffer[FS//2:]  # keep last 0.5 sec for overlap

        # Skip very quiet audio
        if np.max(np.abs(chunk)) < 0.01:
            return  

        mfcc_chunk = make_mfcc(chunk)
        sim = 1 - cosine(wake_mfcc.flatten(), mfcc_chunk.flatten())

        if sim > 0.88:  # higher threshold to reduce false triggers
            print(f"Wake word detected! Similarity: {sim:.2f}")
            record_command()
            buffer = np.zeros(0, dtype=np.float32)
            break

# -----------------------------
# Main loop
# -----------------------------
if __name__ == "__main__":
    print("Listening for wake word 'hey bro'...")
    with sd.InputStream(samplerate=FS, channels=1, callback=audio_callback):
        while True:
            try:
                sd.sleep(1000)
            except KeyboardInterrupt:
                print("Exiting...")
                break
