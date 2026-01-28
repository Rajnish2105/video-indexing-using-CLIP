# CLIP Video Indexing & Semantic Search

A minimal video indexing and semantic search system built with **FastAPI**, **CLIP**, and **SceneDetect**.
It enables natural-language search over video content with accurate **scene-level timestamps**.

---

## Overview

This project indexes videos by detecting scene boundaries, extracting representative frames, and generating CLIP embeddings for each scene.
Text queries are embedded into the same vector space, allowing semantic similarity search across videos and scenes.

The system returns **exact timestamps**, frame ranges, and similarity scores for matching moments in a video.

---

## Key Features

- Scene-based video indexing
- Text-to-video and text-to-scene semantic search
- Millisecond-precision scene timestamps
- Video-level and scene-level search modes
- SQLite-based storage for embeddings and metadata
- Suppressed FFmpeg / OpenCV decoder warnings
- Lightweight, extensible Python codebase

---

## Tech Stack

- **FastAPI** – API framework
- **CLIP** (`openai/clip-vit-base-patch32`) – vision–language embeddings
- **SceneDetect** – scene boundary detection
- **OpenCV / FFmpeg** – video decoding
- **SQLite** – metadata and embedding storage
- **uv** – Python package manager

---

## Project Structure

```
improved_version/
├── indexer_improved.py   # Video indexing with scene timestamps
├── search_improved.py    # Semantic search (video & scene level)
└── main_improved.py      # Demo / example usage
```

---

## Installation

This project uses **uv** for dependency management.

```bash
uv sync
```

---

## Usage

### Index a Video

```python
from indexer_improved import index_video

video_id, scene_ids = index_video("./video/my_video.mp4")
```

Indexes the video by:

- Detecting scenes
- Generating CLIP embeddings
- Storing timestamps, frame ranges, and embeddings

---

### Video-Level Search

Returns the best matching scene per video.

```python
from search_improved import search_videos

results = search_videos("person jumping", top_n=3)
```

---

### Scene-Level Search

Returns the top N matching scenes across all videos.

```python
from search_improved import search_scenes

results = search_scenes("sunset over ocean", top_n=5)
```

---

## Search Output

Each result includes:

- `video_uri`
- `scene_number`
- `start_time` / `end_time` (seconds)
- `start_time_formatted` / `end_time_formatted` (HH:MM:SS.mmm)
- `duration`
- `start_frame` / `end_frame`
- `score` (CLIP similarity)

---

## Timestamp Handling

SceneDetect provides scene boundaries as `FrameTimecode` objects.
Timestamps and frame indices are extracted and stored alongside CLIP embeddings for precise temporal search.

---

## Search Modes

### Video-Level Search

- Evaluates all scenes per video
- Returns the best matching scene for each video
- Useful for identifying relevant videos

### Scene-Level Search

- Evaluates all scenes globally
- Returns exact matching moments
- Useful for precise navigation and playback

---

## Database Schema

The SQLite database contains:

- **video_metadata** – video and scene metadata (JSON)
- **scene_embeddings** – CLIP embeddings per scene
- **scene_index** – mapping between videos and scenes

---

## Logging & Warning Suppression (Optional)

FFmpeg `mmco: unref short failure` warnings are non-fatal and suppressed during processing.

```python
import logging
import cv2

logging.getLogger("libav").setLevel(logging.ERROR)
cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
```

---

## Limitations

- CLIP does not generate timestamps; it only produces embeddings
- Timestamp accuracy depends on scene detection quality
- Designed for experimentation and prototyping

---

## Future Improvements

- FastAPI HTTP endpoints
- Thumbnail generation per scene
- Video player deep-links with timestamps
- Batch directory indexing
- Metadata-aware filtering

---

## License

MIT
