import os
import re
import pandas as pd
from yt_dlp import YoutubeDL

# =========================
# 1. Setup Folders
# =========================
os.makedirs('dataset/audio', exist_ok=True)
os.makedirs('dataset/images', exist_ok=True)
os.makedirs('dataset/lyrics', exist_ok=True)

# =========================
# 2. Helpers
# =========================
def safe_filename(name):
    return re.sub(r'[\\/*?:"<>|]', "", name)

# =========================
# 3. Get 100 Songs Automatically
# =========================
def get_songs_from_youtube(query="top 100 english songs official audio", max_results=100):
    ydl_opts = {
        'quiet': True,
        'extract_flat': True
    }

    with YoutubeDL(ydl_opts) as ydl:
        results = ydl.extract_info(f"ytsearch{max_results}:{query}", download=False)

    songs = []
    for entry in results['entries']:
        songs.append({
            "title": entry['title'],
            "artist": "unknown",
            "url": f"https://www.youtube.com/watch?v={entry['id']}"
        })

    return songs

song_list = get_songs_from_youtube()

print(f"Fetched {len(song_list)} songs.")

# =========================
# 4. Download Function
# =========================
def download_song_data(song):
    title = safe_filename(song["title"])

    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': f'dataset/audio/{title}.%(ext)s',
        'writethumbnail': True,
        'ffmpeg_location': r"C:\Users\Admin\Downloads\ffmpeg-8.1-full_build\ffmpeg-8.1-full_build\bin",
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
    }

    with YoutubeDL(ydl_opts) as ydl:
        ydl.download([song["url"]])

    # Move thumbnail
    thumb_src = f'dataset/audio/{title}.jpg'
    thumb_dst = f'dataset/images/{title}.jpg'

    if os.path.exists(thumb_src):
        os.rename(thumb_src, thumb_dst)

    return {
        "title": song["title"],
        "audio_path": f"dataset/audio/{title}.mp3",
        "image_path": f"dataset/images/{title}.jpg"
    }

# =========================
# 5. Execution
# =========================
metadata = []

for i, song in enumerate(song_list):
    print(f"[{i+1}/{len(song_list)}] Downloading: {song['title']}")

    try:
        data = download_song_data(song)
        metadata.append(data)
    except Exception as e:
        print(f"Skipped {song['title']} due to error: {e}")

# =========================
# 6. Save Metadata
# =========================
df = pd.DataFrame(metadata)
df.to_csv("dataset/metadata.csv", index=False)

print("✅ Step Complete: Dataset + Metadata Ready!")