import sounddevice as sd
import numpy as np
import librosa
import tensorflow as tf
import subprocess

model = tf.keras.models.load_model("keyword_model.h5")
TARGET_WORDS = ["on", "off"]
COMMAND_MAPPING = {"on": "notepad.exe", "off": "calc.exe"}
CONF_THRESHOLD = 0.5  # lower for testing

def record(duration=1, fs=16000):
    print("Recording...")
    rec = sd.rec(int(duration*fs), samplerate=fs, channels=1, dtype='float32')
    sd.wait()
    return rec.flatten()

def make_mfcc(y, sr=16000):
    MAX_LEN = sr
    if len(y) > MAX_LEN:
        y = y[:MAX_LEN]
    else:
        y = np.pad(y, (0, MAX_LEN - len(y)))
    # Normalize
    y = y / np.max(np.abs(y))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T
    MAX_FRAMES = 32
    if mfcc.shape[0] > MAX_FRAMES:
        mfcc = mfcc[:MAX_FRAMES,:]
    else:
        pad = np.zeros((MAX_FRAMES - mfcc.shape[0], mfcc.shape[1]))
        mfcc = np.vstack([mfcc, pad])
    return mfcc[np.newaxis,...,np.newaxis]

# Record once
audio = record(1)
features = make_mfcc(audio)
pred = model.predict(features)[0]
idx = pred.argmax()
conf = pred[idx]

word = TARGET_WORDS[idx]
print(f"Predicted: {word} | Confidence: {conf:.2f}")

if conf > CONF_THRESHOLD:
    print(f"Executing: {COMMAND_MAPPING[word]}")
    subprocess.Popen([COMMAND_MAPPING[word]])
else:
    print("Low confidence — try again")
