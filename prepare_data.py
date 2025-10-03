import os, glob
import librosa
import numpy as np

DATA_DIR = "speech_commands"
TARGET_WORDS = ["on", "off"]  # only your commands
SAMPLE_RATE = 16000
MAX_LEN = SAMPLE_RATE  # 1-second audio
MAX_FILES_PER_WORD = 100  # number of recordings per word

def load_words(data_dir, words):
    X, Y = [], []
    for i, w in enumerate(words):
        folder = os.path.join(data_dir, w)
        if not os.path.exists(folder):
            print(f"Folder {folder} does not exist. Please add recordings.")
            continue
        files = glob.glob(os.path.join(folder, "*.wav"))[:MAX_FILES_PER_WORD]
        for f in files:
            y, sr = librosa.load(f, sr=SAMPLE_RATE)
            # Trim or pad to 1 second
            if len(y) > MAX_LEN:
                y = y[:MAX_LEN]
            else:
                y = np.pad(y, (0, MAX_LEN - len(y)))
            # Normalize audio
            y = y / np.max(np.abs(y))
            # Convert to MFCC
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T
            X.append(mfcc)
            Y.append(i)
    return X, Y

X, Y = load_words(DATA_DIR, TARGET_WORDS)

# Pad/truncate MFCCs to 32 frames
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

# Save compressed
np.savez_compressed("data.npz", X=X, Y=Y)
print("Data prepared and saved! Shapes:", X.shape, Y.shape)
