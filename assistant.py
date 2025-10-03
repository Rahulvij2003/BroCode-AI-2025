import os
import numpy as np
import subprocess
from record_audio import record_and_save
from features import extract_features
from neural_net import SimpleNN

def predict_command(model, file="command.wav"):
    features = extract_features(file).reshape(1, -1)
    output = model.forward(features)
    prediction = np.argmax(output, axis=1)[0]

    commands = ["open_notepad", "open_calc", "shutdown"]
    command = commands[prediction]
    print(f"🤖 Predicted Command: {command}")

    # Execute the action
    if command == "open_notepad":
        subprocess.Popen(["notepad.exe"])
    elif command == "open_calc":
        subprocess.Popen(["calc.exe"])
    elif command == "shutdown":
        print("⚠️ Shutdown command predicted. Not executing automatically.")
        # Uncomment the next line ONLY if you really want to shutdown
        # os.system("shutdown /s /t 1")

if __name__ == "__main__":
    # Load model
    feature_vector_length = extract_features("command.wav").shape[0]
    model = SimpleNN(input_size=feature_vector_length, hidden_size=64, output_size=3)
    model_params = np.load("model.npz", allow_pickle=True)
    model.W1, model.b1, model.W2, model.b2 = (
        model_params["W1"], model_params["b1"], model_params["W2"], model_params["b2"]
    )

    # Record **once**
    print("\n🎤 Speak a command (Notepad, Calculator, Shutdown)...")
    record_and_save("command.wav")
    predict_command(model)
