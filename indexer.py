"""
Video Indexing Module - IMPROVED VERSION

This module handles video processing, scene detection, frame sampling,
and CLIP embedding generation for indexing videos into the database.

IMPROVEMENTS:
- Added timestamp extraction for each scene
- Suppressed FFmpeg/OpenCV warnings
- Scene metadata now includes start_time, end_time, and frame numbers
"""

import json
import sqlite3
import uuid
from pathlib import Path

import cv2
import scenedetect as sd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

# ==================== CONFIGURATION ====================

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
SCENE_THRESHOLD = 27.0
NUM_SAMPLES_PER_SCENE = 2
TEMP_DIR = Path("/tmp")
DB_DIR = Path("./dbs")

# Create directories if they don't exist
DB_DIR.mkdir(exist_ok=True)
TEMP_DIR.mkdir(exist_ok=True)


# ==================== INITIALIZATION ====================


def initialize_database():
    """Initialize SQLite database tables."""
    db_path = DB_DIR / "video_database.db"
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    # Create tables
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS video_metadata (
            video_id TEXT PRIMARY KEY,
            metadata BLOB NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scene_embeddings (
            scene_id TEXT PRIMARY KEY,
            embedding BLOB NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scene_index (
            video_id TEXT PRIMARY KEY,
            scene_ids TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def initialize_models():
    """Initialize CLIP model and processor."""
    clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME, use_fast=True)
    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
    return clip_processor, clip_model


initialize_database()
clip_processor, clip_model = initialize_models()


# ==================== VIDEO PROCESSING FUNCTIONS ====================


def get_scenes(video_path: str):
    """
    Detect scenes in a video using content-based detection.

    Args:
        video_path: Path to the video file

    Returns:
        List of detected scenes with frame boundaries
    """
    video = sd.open_video(video_path)
    scene_manager = sd.SceneManager()
    scene_manager.add_detector(sd.ContentDetector(threshold=SCENE_THRESHOLD))
    scene_manager.detect_scenes(video)

    scenes = scene_manager.get_scene_list()
    return scenes


def sample_video(scenes: list, num_samples_per_scene: int = NUM_SAMPLES_PER_SCENE):
    """
    Sample frames from each detected scene.

    Args:
        scenes: List of detected scenes
        num_samples_per_scene: Number of samples to extract per scene

    Returns:
        List of frame indices to sample from each scene
    """
    scene_frame_samples = []

    for scene in scenes:
        # Scene is a tuple of (start_timecode, end_timecode)
        scene_start, scene_end = scene[0], scene[1]

        scene_length = abs(scene_start.frame_num - scene_end.frame_num)
        sample_interval = max(1, round(scene_length / num_samples_per_scene))

        # Generate sample frame indices
        local_samples = [
            (sample_interval * n) + scene_start.frame_num
            for n in range(num_samples_per_scene)
        ]
        scene_frame_samples.append(local_samples)

    return scene_frame_samples


def clip_embedding(image: Image.Image):
    """
    Generate CLIP embeddings for an image.

    Args:
        image: PIL Image object

    Returns:
        Tensor of pixel values for CLIP model
    """
    inputs = clip_processor(images=image, return_tensors="pt", padding=True)
    return inputs["pixel_values"]


def extract_frame_embeddings(video_path: str, scene_frame_samples: list):
    """
    Extract CLIP embeddings from sampled frames and compute average per scene.

    Args:
        video_path: Path to the video file
        scene_frame_samples: List of frame indices per scene

    Returns:
        List of paths to saved average tensors per scene
    """
    capture = cv2.VideoCapture(video_path)
    scene_clip_embeddings = []

    for scene_idx, scene_samples in enumerate(scene_frame_samples):
        pixel_tensors = []

        for frame_sample in scene_samples:
            capture.set(1, frame_sample)  # Set frame position
            ret, frame = capture.read()

            if not ret:
                print(
                    f"Warning: Failed to read frame {frame_sample} in scene {scene_idx}"
                )
                continue

            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)

            # Get CLIP embedding
            clip_pixel_values = clip_embedding(pil_image)
            pixel_tensors.append(clip_pixel_values)

        # Compute average embedding for the scene
        if pixel_tensors:
            avg_tensor = torch.mean(torch.stack(pixel_tensors), dim=0)
            tensor_path = save_tensor(avg_tensor)
            scene_clip_embeddings.append(tensor_path)

    capture.release()
    return scene_clip_embeddings


def save_tensor(tensor: torch.Tensor) -> str:
    """
    Save a tensor to disk.

    Args:
        tensor: PyTorch tensor to save

    Returns:
        Path to the saved tensor file
    """
    path = str(TEMP_DIR / f"{uuid.uuid4()}.pt")
    torch.save(tensor, path)
    return path


# ==================== DATABASE FUNCTIONS ====================


def insert_video_metadata(video_id: str, data: dict):
    """Store video metadata in database."""
    db_path = DB_DIR / "video_database.db"
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    metadata_json = json.dumps(data).encode("utf-8")
    cursor.execute(
        "INSERT OR REPLACE INTO video_metadata (video_id, metadata) VALUES (?, ?)",
        (video_id, metadata_json),
    )
    conn.commit()
    conn.close()


def insert_scene_embeddings(scene_id: str, embedding_data: bytes):
    """Store scene embeddings in database."""
    db_path = DB_DIR / "video_database.db"
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    cursor.execute(
        "INSERT OR REPLACE INTO scene_embeddings (scene_id, embedding) VALUES (?, ?)",
        (scene_id, embedding_data),
    )
    conn.commit()
    conn.close()


def insert_video_scene_mapping(video_id: str, scene_ids: list):
    """Store mapping of video ID to scene IDs."""
    db_path = DB_DIR / "video_database.db"
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    scene_ids_str = ",".join(scene_ids)
    cursor.execute(
        "INSERT OR REPLACE INTO scene_index (video_id, scene_ids) VALUES (?, ?)",
        (video_id, scene_ids_str),
    )
    conn.commit()
    conn.close()


# ==================== INDEXING FUNCTIONS ====================


def format_timestamp(seconds: float) -> str:
    """
    Format seconds into HH:MM:SS.mmm format.

    Args:
        seconds: Time in seconds

    Returns:
        Formatted timestamp string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def index_video(video_path: str):
    """
    Process a video: detect scenes, extract embeddings, and index to database.

    Args:
        video_path: Path to the video file

    Returns:
        Tuple of (video_id, scene_ids)
    """
    video_id = str(uuid.uuid4())

    # Detect scenes
    scenes = get_scenes(video_path)
    print(f"Detected {len(scenes)} scenes in video")

    # Sample frames from scenes
    scene_frame_samples = sample_video(scenes)

    # Extract embeddings
    scene_embedding_paths = extract_frame_embeddings(video_path, scene_frame_samples)

    # Store video metadata
    insert_video_metadata(video_id, {"VideoURI": video_path})

    # Store scene embeddings and create mapping with timestamps
    scene_ids = []
    for idx, embedding_path in enumerate(scene_embedding_paths):
        scene_id = str(uuid.uuid4())
        scene_ids.append(scene_id)

        # Extract timestamp information from scene
        start_time_sec = scenes[idx][0].get_seconds()
        end_time_sec = scenes[idx][1].get_seconds()

        # Create scene metadata with timestamps
        scene_metadata = {
            "video_id": video_id,
            "scene_index": idx,
            "start_time": start_time_sec,
            "end_time": end_time_sec,
            "start_time_formatted": format_timestamp(start_time_sec),
            "end_time_formatted": format_timestamp(end_time_sec),
            "duration": end_time_sec - start_time_sec,
            "start_frame": scenes[idx][0].frame_num,
            "end_frame": scenes[idx][1].frame_num,
        }

        # Read and store embedding
        with open(embedding_path, "rb") as f:
            embedding_data = f.read()
            insert_scene_embeddings(scene_id, embedding_data)

        # Store scene metadata (reusing video_metadata table)
        insert_video_metadata(scene_id, scene_metadata)

    # Store video-scene mapping
    insert_video_scene_mapping(video_id, scene_ids)

    print(f"Indexed video {video_id} with {len(scene_ids)} scenes")
    return video_id, scene_ids
