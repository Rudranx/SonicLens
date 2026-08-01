from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI
import time
import numpy as np
import faiss
import json
import concurrent.futures

app = FastAPI()
app.mount("/frontend", StaticFiles(directory="frontend"), name="frontend")
app.mount("/dataset", StaticFiles(directory="dataset"), name="dataset")

index_lyrics = faiss.read_index("app/db/index_lyrics.bin")
index_image  = faiss.read_index("app/db/index_image.bin")
index_audio  = faiss.read_index("app/db/index_audio.bin")
index_video  = faiss.read_index("app/db/index_video.bin")

song_names = np.load("app/db/song_names.npy").tolist()
video_map = {
    "21 Savage - Bank Account (Official Audio)": "pKzY3G5c7cA",
    "500 Miles - Inside Llewyn Davis": "o1tj2zJ2Wvg",
    "Alan Jackson - Remember When (Official HD Video)": "TTA2buWlNyM",
    "All The Stars": "JQbjS0_ZfJ0",
    "Ariana Grande - 7 rings (Official Video)": "QYh6mYIJG2Y",
    "Blake Shelton - God's Country (Official Music Video)": "ZEWGyyLiqY4",
    "Bruno Mars - 24K Magic (Official Music Video)": "UqyT8IEBkvY",
    "Central Cee - Doja (Official Music Video)": "dM2Gq2P2l2I",
    "Central Cee x Dave - Sprinter [Music Video]": "l5Y2YF5QbGo",
    "Chris Brown - Under The Influence (Official Video)": "GrAchTdepsU",
    "Christina Perri - A Thousand Years [Official Music Video]": "rtOvBOTyX00",
    "Coldplay - Hymn For The Weekend (Official Video)": "YykjpeuMNEk",
    "Counting Stars": "hT_nvWreIhg",
    "DECADE OF POP • 100 Song Mashup  DJ Earworm (aka Celebrate the Good Times )": "iNzrwh2Z2hQ",
    "Dan + Shay, Justin Bieber - 10,000 Hours (Official Music Video)": "Y2E71oe0aSM",
    "Ellie Goulding - Love Me Like You Do (Official Audio)": "AJtDXIazrMo",
    "Ellie Goulding - Love Me Like You Do (Official Video)": "AJtDXIazrMo",
    "Future - Life Is Good (Official Music Video) ft. Drake": "l0U7SxXHkPY",
    "Halsey - Colors (Official Music Video)": "JGulAZnnTKA",
    "I Wanna Dance with Somebody (Who Loves Me)": "eH3giaIzONA",
    "Jackson Wang - 100 Ways (Official Music Video)": "87VRaM5_bAE",
    "Jaymes Young - Infinity": "s6Y3r5m4X9k",
    "Jonas Blue - Perfect Strangers ft. JP Cooper": "p3yX2gW0Z1M",
    "Juice WRLD - All Girls Are The Same (Official Music Video)": "h3EJICKwITw",
    "Justin Bieber - Sorry (Lyric Video)": "fRh_vgS2dFE",
    "Lana Del Rey - Say Yes To Heaven (Official Audio)": "MiAoetOXKcY",
    "Lana Del Rey - White Mustang (Official Music Video)": "6c6H9v1G6yQ",
    "Liam Payne, Rita Ora - For You (Fifty Shades Freed)": "SxGLPVvNjvY",
    "Lukas Graham - 7 Years [Official Music Video]": "LHCob76kigA",
    "Lukas Graham - 7 Years": "LHCob76kigA",
    "Major Lazer - Cold Water (feat. Justin Bieber & MØ) [Official Dance Video]": "a59gmGkq_pw",
    "Maroon 5 - Girls Like You ft. Cardi B (Volume 2) (Official Music Video)": "aJOTlE1K90k",
    "Most Requested Reggae Songs 2026  Top 100 Best Relaxing English Music Playlist For Chills": "2Vv-BfVoq4g",
    "Music Mix 2026 #44 Party Club Dance 2026  Best Remixes Of Popular Songs 2025 MEGAMIX (DJ Silviu M)": "UqyT8IEBkvY",
    "Owl City - Fireflies (Official Music Video)": "psuRGfAaju4",
    "Peter Andre - Mysterious Girl (Official Music Video)": "iqIq4B1rgl4",
    "Prateek Kuhad - Co2 (Official Audio)": "2k2sP6f8p6Q",
    "Roddy Ricch - The Box [Official Audio]": "UNZqm3dxd2w",
    "Selena Gomez - People You Know (Official Lyrics)": "z3Xq1Y9d1u8",
    "Shape of You": "JGwWNGJdvx8",
    "So Will I (100 Billion X) - Hillsong Worship": "C2U7ffUM5Ec",
    "The Chainsmokers - Closer (Lyric) ft. Halsey": "PT2_F-1esPk",
    "The Weeknd - Blinding Lights (Official Audio)": "4NRXx6U8ABQ",
    "The Weeknd – Blinding Lights (Official Lyrics)": "4NRXx6U8ABQ",
    "Top Hits 2026 Playlist 🎧 Latest Top Songs 2026 🎧 Spotify Playlist 2026 🎶 Pop Music 2026": "hT_nvWreIhg",
    "Toto - Africa (Official HD Video)": "FTQbiNvZqaY",
    "UK Official Singles Chart Top 100 (April 17th, 2026)": "hT_nvWreIhg",
    "🐰🩶Spotify Trending Music 2026 ~ Chill and Positive English Songs Playlist  Viral Tiktok Music 2026": "hT_nvWreIhg"
}
with open("timestamp_library.json") as f:
    master_timestamps = json.load(f)



from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')

def unify_vec(vec):
    import numpy as np
    import faiss

    vec = np.array(vec).reshape(1, -1).astype('float32')

    d = 512  # must match FAISS

    if vec.shape[1] < d:
        vec = np.pad(vec, ((0,0),(0, d - vec.shape[1])))
    else:
        vec = vec[:, :d]

    faiss.normalize_L2(vec)
    return vec

@app.get("/search")
def search(query: str):

    total_start = time.time()

    q_vec = unify_vec(model.encode([query]))

    
    def search_lyrics():
        start = time.time()
        idx = index_lyrics.search(q_vec, 1)[1][0][0]
        return idx, time.time() - start

    def search_image():
        start = time.time()
        idx = index_image.search(q_vec, 1)[1][0][0]
        return idx, time.time() - start

    def search_audio():
        start = time.time()
        idx = index_audio.search(q_vec, 1)[1][0][0]
        return idx, time.time() - start

    def search_video():
        start = time.time()
        idx = index_video.search(q_vec, 1)[1][0][0]
        return idx, time.time() - start

    with concurrent.futures.ThreadPoolExecutor() as executor:
        f1 = executor.submit(search_lyrics)
        f2 = executor.submit(search_image)
        f3 = executor.submit(search_audio)
        f4 = executor.submit(search_video)

        r1, t1 = f1.result()
        r2, t2 = f2.result()
        r3, t3 = f3.result()
        r4, t4 = f4.result()

    
    final_idx = r1
    name = song_names[final_idx]

    total_time = time.time() - total_start

    return {
        "song": name,
        "image": f"/dataset/images/{name}.webp",
        "audio": f"/dataset/audio/{name}.mp3",
        "video": video_map.get(name, "JGwWNGJdvx8"),
        "lyrics": master_timestamps.get(name, []),
        "latency": {
            "total": total_time,
            "lyrics": t1,
            "image": t2,
            "audio": t3,
            "video": t4
        }
    }