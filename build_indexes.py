import os
import faiss
import numpy as np
import torch
import clip
import laion_clap
import yt_dlp
import cv2
from PIL import Image
from sentence_transformers import SentenceTransformer

# =========================
# Setup
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

d = 512

# =========================
# Load Models
# =========================
print("Loading models...")

text_model = SentenceTransformer('all-MiniLM-L6-v2').to(device)
clip_model, preprocess = clip.load("ViT-B/32", device=device)

clap_model = laion_clap.CLAP_Module(enable_fusion=False)
clap_model.load_ckpt()
clap_model.to(device)

# =========================
# FAISS Indexes
# =========================
index_lyrics = faiss.IndexFlatL2(d)
index_image  = faiss.IndexFlatL2(d)
index_audio  = faiss.IndexFlatL2(d)
index_video  = faiss.IndexFlatL2(d)

song_names = []

# =========================
# Helper
# =========================
def unify_vec(vec):
    if torch.is_tensor(vec):
        vec = vec.detach().cpu().numpy()

    vec = vec.reshape(1, -1).astype('float32')

    if vec.shape[1] < d:
        vec = np.pad(vec, ((0,0),(0,d - vec.shape[1])))
    else:
        vec = vec[:, :d]

    faiss.normalize_L2(vec)
    return vec

# =========================
# Video Embedding
# =========================
def get_video_embedding(url):
    try:
        ydl_opts = {
            'format': 'best[height<=360]',
            'quiet': True,
            'no_warnings': True
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            video_url = info['url']

        cap = cv2.VideoCapture(video_url)
        cap.set(cv2.CAP_PROP_POS_MSEC, 10000)

        success, frame = cap.read()
        cap.release()

        if success:
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            img_input = preprocess(image).unsqueeze(0).to(device)

            with torch.no_grad():
                v_vec = unify_vec(clip_model.encode_image(img_input))

            return v_vec

    except Exception as e:
        print(f"⚠️ Video error: {e}")

    return np.zeros((1, d), dtype='float32')

# =========================
# MAIN LOOP
# =========================
lyrics_dir = "dataset/lyrics"

files = sorted([f for f in os.listdir(lyrics_dir) if f.endswith(".txt")])

print(f"🛠️ Indexing {len(files)} songs...")

for file in files:
    name = file.replace(".txt", "")
    song_names.append(name)

    print(f"Processing: {name}")

    # 🔹 TEXT
    with open(os.path.join(lyrics_dir, file), 'r', encoding='utf-8') as f:
        l_vec = unify_vec(text_model.encode([f.read()]))
        index_lyrics.add(l_vec)

    # 🔹 IMAGE
    img_path = f"dataset/images/{name}.jpg"
    if not os.path.exists(img_path):
        img_path = f"dataset/images/{name}.webp"

    if os.path.exists(img_path):
        img = Image.open(img_path).convert("RGB")
        img_input = preprocess(img).unsqueeze(0).to(device)

        with torch.no_grad():
            i_vec = unify_vec(clip_model.encode_image(img_input))

        index_image.add(i_vec)
    else:
        index_image.add(np.zeros((1, d), dtype='float32'))

    # 🔹 AUDIO
    audio_path = f"dataset/audio/{name}.mp3"

    if os.path.exists(audio_path):
        a_vec = unify_vec(
            clap_model.get_audio_embedding_from_filelist(
                x=[audio_path],
                use_tensor=False
            )
        )
        index_audio.add(a_vec)
    else:
        index_audio.add(np.zeros((1, d), dtype='float32'))

    # 🔹 VIDEO (using search instead of hardcoded IDs)
    query = f"{name} official music video"

    try:
        with yt_dlp.YoutubeDL({'quiet': True}) as ydl:
            info = ydl.extract_info(f"ytsearch1:{query}", download=False)
            video_url = f"https://www.youtube.com/watch?v={info['entries'][0]['id']}"

        v_vec = get_video_embedding(video_url)

    except Exception:
        v_vec = np.zeros((1, d), dtype='float32')

    index_video.add(v_vec)

# =========================
# SAVE EVERYTHING
# =========================
os.makedirs("app/db", exist_ok=True)

faiss.write_index(index_lyrics, "app/db/index_lyrics.bin")
faiss.write_index(index_image,  "app/db/index_image.bin")
faiss.write_index(index_audio,  "app/db/index_audio.bin")
faiss.write_index(index_video,  "app/db/index_video.bin")

np.save("app/db/song_names.npy", np.array(song_names))

print(f"\n✅ Done! Indexed {len(song_names)} songs across 4 modalities")