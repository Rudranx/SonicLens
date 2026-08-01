import whisper
import os
import json


model_asr = whisper.load_model("base")

audio_dir = "dataset/audio"
lyrics_dir = "dataset/lyrics"

os.makedirs(lyrics_dir, exist_ok=True)

master_timestamps = {}

for file in os.listdir(audio_dir):
    if file.endswith(".mp3"):
        song_name = file.replace(".mp3", "")

        txt_path = os.path.join(lyrics_dir, f"{song_name}.txt")
        json_path = os.path.join(lyrics_dir, f"{song_name}.json")

        # ✅ Skip if already processed (VERY IMPORTANT)
        if os.path.exists(txt_path) and os.path.exists(json_path):
            print(f"⏭️ Skipping: {song_name}")
            continue

        print(f"🕒 Processing: {song_name}...")

        audio_path = os.path.join(audio_dir, file)

        result = model_asr.transcribe(
            audio_path,
            fp16=False  # important for CPU
        )

        
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(result["text"])

        
        timestamps = [
            {
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"].strip()
            }
            for seg in result["segments"]
        ]

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(timestamps, f, indent=2)

        # Also store in master dict
        master_timestamps[song_name] = timestamps

print("✅ ASR & Timestamping Complete!")


with open("timestamp_library.json", "w", encoding="utf-8") as f:
    json.dump(master_timestamps, f, indent=2)