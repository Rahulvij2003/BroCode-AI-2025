import os, glob
import numpy as np
import librosa

# Dataset paths
DATA_DIR = "datasets/speech_commands"
TARGET_WORDS = ["yes","no","up","down","left","right","on","off","stop","go"]  # select commands
FS = 16000  # Sample rate
MAX_LEN = FS  # 1 second

def load_audio(dataset_path, words):
    X, Y = [], []
    for i, word in enumerate(words):
        files = glob.glob(os.path.join(dataset_path, word, "*.wav"))
        for f in files:
            y, sr = librosa.load(f, sr=FS)
            # Trim or pad
            if len(y) > MAX_LEN:
                y = y[:MAX_LEN]
            else:
                y = np.pad(y, (0, MAX_LEN - len(y)))
            # MFCC features
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T
            X.append(mfcc)
            Y.append(i)
    return np.array(X), np.array(Y)

X, Y = load_audio(DATA_DIR, TARGET_WORDS)

# Pad/truncate MFCC frames to 32
MAX_FRAMES = 32
def pad_mfcc(m):
    if m.shape[0] > MAX_FRAMES:
        return m[:MAX_FRAMES, :]
    else:
        pad = np.zeros((MAX_FRAMES - m.shape[0], m.shape[1]))
        return np.vstack([m, pad])

X = np.array([pad_mfcc(m) for m in X])
Y = np.array(Y)

# Shuffle
idx = np.arange(len(X))
np.random.shuffle(idx)
X, Y = X[idx], Y[idx]

# Save prepared data
np.save("X.npy", X)
np.save("Y.npy", Y)
print("Data prepared. Shapes:", X.shape, Y.shape)
