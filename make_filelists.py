import os
from glob import glob

# CHANGE THIS ONLY IF YOUR DATA DIRECTORY IS DIFFERENT
DATA_PATH = r"C:\Users\Shaik\OneDrive\Desktop\paper\vocos\.venv\data\LibriTTS\dev-clean"

OUTPUT_DIR = "filelists"
os.makedirs(OUTPUT_DIR, exist_ok=True)

wav_paths = glob(os.path.join(DATA_PATH, "**", "*.wav"), recursive=True)
wav_paths = sorted(wav_paths)

print(f"Total WAV files found: {len(wav_paths)}")

# 90% train - 10% val split
split_idx = int(len(wav_paths) * 0.9)
train_files = wav_paths[:split_idx]
val_files = wav_paths[split_idx:]

with open(os.path.join(OUTPUT_DIR, "train.txt"), "w") as f:
    for p in train_files:
        f.write(p + "\n")

with open(os.path.join(OUTPUT_DIR, "val.txt"), "w") as f:
        for p in val_files:
            f.write(p + "\n")

print("Filelists created:")
print("filelists/train.txt")
print("filelists/val.txt")
