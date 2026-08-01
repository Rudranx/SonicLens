import os
import json

audio_dir = "dataset/audio"
image_dir = "dataset/images"
lyrics_dir = "dataset/lyrics"

# Load video map if exists
video_map = {}
if os.path.exists("app/db/video_map.json"):
    with open("app/db/video_map.json") as f:
        video_map = json.load(f)

# Get all song names from audio (source of truth)
audio_songs = set([os.path.splitext(f)[0] for f in os.listdir(audio_dir) if f.endswith(".mp3")])

print(f"Total songs (audio): {len(audio_songs)}\n")

missing = {
    "images": [],
    "lyrics_txt": [],
    "lyrics_json": [],
    "video": []
}

for song in sorted(audio_songs):

    # image
    if not (os.path.exists(f"{image_dir}/{song}.jpg") or os.path.exists(f"{image_dir}/{song}.webp")):
        missing["images"].append(song)

    # lyrics txt
    if not os.path.exists(f"{lyrics_dir}/{song}.txt"):
        missing["lyrics_txt"].append(song)

    # lyrics json (timestamps)
    if not os.path.exists(f"{lyrics_dir}/{song}.json"):
        missing["lyrics_json"].append(song)

    # video
    if video_map and song not in video_map:
        missing["video"].append(song)

# =====================
# REPORT
# =====================
print("🔍 DATA CHECK REPORT\n")

for key, val in missing.items():
    print(f"{key.upper()} missing: {len(val)}")
    if val:
        print("   ", val[:5], "..." if len(val) > 5 else "")
    print()

# Perfect songs
perfect = [
    s for s in audio_songs
    if s not in missing["images"]
    and s not in missing["lyrics_txt"]
    and s not in missing["lyrics_json"]
]

print(f"✅ Fully usable songs: {len(perfect)}")