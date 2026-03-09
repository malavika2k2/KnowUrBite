import librosa
import soundfile as sf
import os

folders = [
    "data/raw/audio/pure",
    "data/raw/audio/adulterated"
]

for folder in folders:
    for file in os.listdir(folder):
        if file.endswith(".mp3"):
            mp3_path = os.path.join(folder, file)
            wav_path = mp3_path.replace(".mp3", ".wav")

            y, sr = librosa.load(mp3_path, sr=16000, mono=True)
            sf.write(wav_path, y, sr)

            print(f"Converted: {file}")

print("✅ All MP3 files converted to WAV")
