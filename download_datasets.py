import urllib.request, tarfile, os

# Create folder if not exist
os.makedirs("datasets", exist_ok=True)

# 1️⃣ Google Speech Commands
url_speech = "http://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
fname_speech = "datasets/speech_commands_v0.02.tar.gz"

if not os.path.exists("datasets/speech_commands"):
    print("Downloading Google Speech Commands dataset...")
    urllib.request.urlretrieve(url_speech, fname_speech)
    print("Download complete. Extracting...")

    # Safe extraction to avoid Python 3.14 warning
    with tarfile.open(fname_speech, "r:gz") as tar:
        def is_within_directory(directory, target):
            abs_directory = os.path.abspath(directory)
            abs_target = os.path.abspath(target)
            return abs_target.startswith(abs_directory)
        for member in tar.getmembers():
            member_path = os.path.join("datasets/speech_commands", member.name)
            if not is_within_directory("datasets/speech_commands", member_path):
                raise Exception("Attempted Path Traversal in Tar File")
        tar.extractall("datasets/speech_commands")
    print("Extraction complete!")

# 2️⃣ Mozilla Common Voice (Optional)
print("Skipping Common Voice download for now. If needed, download manually from:")
print("https://commonvoice.mozilla.org/en/datasets")
