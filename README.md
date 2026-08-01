# SonicLens
### Semantic Audio Retrieval and Intelligent Music Playback

## Overview

SonicLens is an AI-powered music retrieval platform that enables users to search their local music collection using natural language instead of filenames or metadata.

The system converts song lyrics into dense vector embeddings, performs high-speed semantic similarity search using FAISS, and presents the most relevant track alongside synchronized lyrics and playback controls through a Streamlit interface.

Unlike traditional music players, SonicLens understands contextual queries such as:

> relaxing instrumental for studying

> songs about heartbreak

> energetic workout music

---

## Features

- Natural language music search
- Semantic embedding generation using Sentence Transformers
- High-performance vector indexing with FAISS
- Automatic dataset preparation from online sources
- Time-synchronized lyrics generated using Whisper
- Local-first deployment with Streamlit
- Modular indexing pipeline for large music libraries
- Interactive web interface

## System Architecture

```mermaid
flowchart LR
A[User Query] --> B[Sentence Transformer]
B --> C[FAISS Vector Index]
C --> D[Top Matching Song]
D --> E[Metadata Loader]
E --> F[Streamlit Player]
F --> G[Audio Playback]
F --> H[Synchronized Lyrics]
H --> I[Whisper Timestamp Engine]
```

## Data Preparation Pipeline

```mermaid
flowchart LR
A[YouTube URLs] --> B[yt-dlp]
B --> C[Audio Extraction]
B --> D[Album Artwork]
C --> E[Metadata Builder]
E --> F[Embedding Generator]
F --> G[FAISS Index]
G --> H[Local Search Database]
```

## Technology Stack

| Component | Technology |
|------------|------------|
| Frontend | Streamlit |
| Embeddings | Sentence Transformers |
| Vector Database | FAISS |
| Dataset Builder | yt-dlp |
| Speech Alignment | Whisper |
| Backend | Python |
| Data Processing | Pandas, NumPy |

## Project Structure

```text
soniclens/
├── app.py
├── get_data.py
├── dataset/
├── lyrics_index.faiss
├── timestamp_library.json
├── song_names.json
├── video_ids.json
└── requirements.txt
```

## Installation

```bash
git clone <repository-url>
cd soniclens
python -m venv venv
pip install -r requirements.txt
```

## Run

```bash
python get_data.py
streamlit run app.py
```

## Search Workflow

```mermaid
sequenceDiagram
participant User
participant UI
participant Encoder
participant FAISS
participant Player
User->>UI: Enter search query
UI->>Encoder: Generate embedding
Encoder->>FAISS: Similarity Search
FAISS-->>UI: Best Match
UI->>Player: Load Track
Player-->>User: Audio + Lyrics
```

## Future Improvements

- Playlist recommendation engine
- Hybrid metadata + semantic search
- Audio fingerprint matching
- Cross-lingual lyric retrieval
- User preference learning
- Approximate nearest neighbor optimization
