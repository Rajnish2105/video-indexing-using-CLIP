"""
Video Search Module - IMPROVED VERSION

This module handles searching for videos and scenes based on text queries
using CLIP similarity matching against indexed scene embeddings.

IMPROVEMENTS:
- Returns timestamp information for matched scenes
- Shows scene-level results with timestamps
- Better formatted output
"""

import json
import sqlite3
from io import BytesIO
from pathlib import Path

import torch
from transformers import CLIPModel, CLIPProcessor

# ==================== CONFIGURATION ====================

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
DB_DIR = Path("./dbs")
TOP_N_RESULTS = 1


# ==================== INITIALIZATION ====================


def initialize_models():
    """Initialize CLIP model and processor."""
    clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME, use_fast=True)
    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
    return clip_processor, clip_model


clip_processor, clip_model = initialize_models()


# ==================== SEARCH HELPER FUNCTIONS ====================

# db functions to retrieve data
def search_scene_index() -> list:
    """
    Retrieve all video-scene mappings from database.

    Returns:
        List of tuples (video_id, scene_ids)
    """
    records = []
    db_path = DB_DIR / "video_database.db"
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    cursor.execute("SELECT video_id, scene_ids FROM scene_index")
    rows = cursor.fetchall()

    for video_id, scene_ids_str in rows:
        scene_ids = scene_ids_str.split(",")
        records.append((video_id, scene_ids))

    conn.close()
    return records


def get_tensor_by_scene_id(scene_id: str) -> BytesIO:
    """
    Retrieve scene embedding tensor from database.

    Args:
        scene_id: ID of the scene

    Returns:
        BytesIO object containing the tensor data
    """
    db_path = DB_DIR / "video_database.db"
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    cursor.execute(
        "SELECT embedding FROM scene_embeddings WHERE scene_id = ?", (scene_id,)
    )
    row = cursor.fetchone()
    conn.close()

    if row:
        return BytesIO(row[0])
    return BytesIO(b"")


def get_video_metadata_by_id(video_id: str) -> dict:
    """
    Retrieve video metadata from database.

    Args:
        video_id: ID of the video

    Returns:
        Dictionary containing video metadata
    """
    db_path = DB_DIR / "video_database.db"
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    cursor.execute(
        "SELECT metadata FROM video_metadata WHERE video_id = ?", (video_id,)
    )
    row = cursor.fetchone()
    conn.close()

    if row:
        return json.loads(row[0].decode("utf-8"))
    return {}


# actual function that do the computation
def compute_scene_relevance(
    scene_id: str, scene_tensor: BytesIO, query_text: str
) -> tuple:
    """
    Compute CLIP similarity score between scene embedding and query text.

    Args:
        scene_id: ID of the scene
        scene_tensor: BytesIO object containing scene embedding
        query_text: Text query for search

    Returns:
        Tuple of (score, scene_metadata)
    """
    try:
        # Prepare text input
        text_inputs = clip_processor(text=query_text, return_tensors="pt", padding=True)

        # Load image tensor - seek to beginning and specify map_location
        scene_tensor.seek(0)
        image_tensor = torch.load(scene_tensor, map_location="cpu")
        text_inputs["pixel_values"] = image_tensor

        # Compute similarity
        with torch.no_grad():
            outputs = clip_model(**text_inputs)

        logits_per_image = outputs.logits_per_image
        score = logits_per_image.item()

        # Get scene metadata
        scene_metadata = get_video_metadata_by_id(scene_id)

        return score, scene_metadata
    except Exception as e:
        print(f"Warning: Failed to process scene {scene_id}: {e}")
        return 0.0, {}


# ==================== SEARCH FUNCTIONS ====================

def search_videos(query_text: str, top_n: int = TOP_N_RESULTS) -> list:
    """
    Search for videos matching the query text.
    Returns video-level results (best matching scene per video).
    Args:
        query_text: Text query for search
        top_n: Number of top results to return

    Returns:
        List of results with video_id, score, video_uri, and best scene info
    """
    records = search_scene_index()
    results = []

    for video_id, scene_ids in records:
        best_score = -float("inf")
        best_scene_metadata = {}

        # Find the best matching scene in this video
        for scene_id in scene_ids:
            scene_tensor = get_tensor_by_scene_id(scene_id)
            score, scene_metadata = compute_scene_relevance(
                scene_id, scene_tensor, query_text
            )

            if score > best_score:
                best_score = score
                best_scene_metadata = scene_metadata

        results.append((best_score, video_id, best_scene_metadata))

    # Sort by score (descending)
    results.sort(reverse=True, key=lambda x: x[0])

    # Format results
    formatted_results = []
    for score, video_id, scene_metadata in results[:top_n]:
        video_metadata = get_video_metadata_by_id(video_id)

        result = {
            "video_id": video_id,
            "score": score,
            "video_uri": video_metadata.get("VideoURI", "N/A"),
        }

        # Add scene timestamp information if available
        if scene_metadata:
            result["scene_start_time"] = scene_metadata.get(
                "start_time_formatted", "N/A"
            )
            result["scene_end_time"] = scene_metadata.get("end_time_formatted", "N/A")
            result["scene_duration"] = f"{scene_metadata.get('duration', 0):.2f}s"
            result["scene_index"] = scene_metadata.get("scene_index", "N/A")

        formatted_results.append(result)

    return formatted_results


def search_scenes(query_text: str, top_n: int = 5) -> list:
    """
    Search for individual scenes matching the query text across all videos.
    Returns scene-level results.

    Args:
        query_text: Text query for search
        top_n: Number of top scenes to return

    Returns:
        List of scene results with video_id, scene_id, score, timestamps
    """
    records = search_scene_index()
    results = []

    for video_id, scene_ids in records:
        # Evaluate each scene
        for scene_id in scene_ids:
            scene_tensor = get_tensor_by_scene_id(scene_id)
            score, scene_metadata = compute_scene_relevance(
                scene_id, scene_tensor, query_text
            )

            results.append((score, video_id, scene_id, scene_metadata))

    # Sort by score (descending)
    results.sort(reverse=True, key=lambda x: x[0])

    # Format results
    formatted_results = []
    for score, video_id, scene_id, scene_metadata in results[:top_n]:
        video_metadata = get_video_metadata_by_id(video_id)

        result = {
            "video_id": video_id,
            "scene_id": scene_id,
            "score": score,
            "video_uri": video_metadata.get("VideoURI", "N/A"),
            "start_time": scene_metadata.get("start_time_formatted", "N/A"),
            "end_time": scene_metadata.get("end_time_formatted", "N/A"),
            "duration": f"{scene_metadata.get('duration', 0):.2f}s",
            "scene_index": scene_metadata.get("scene_index", "N/A"),
            "start_frame": scene_metadata.get("start_frame", "N/A"),
            "end_frame": scene_metadata.get("end_frame", "N/A"),
        }

        formatted_results.append(result)

    return formatted_results


if __name__ == "__main__":
    # Example usage
    query = input("Enter search query: ")

    search_scenes_results = search_scenes(query, top_n=5)
    for i, res in enumerate(search_scenes_results, 1):
        print(f"Scene {i}")
        print(f"  Video URI: {res['video_uri']}")
        print(f"  Scene #: {res['scene_index']}")
        print(f"  Score: {res['score']:.4f}")
        print(f"  Timestamp: {res['start_time']} - {res['end_time']}")
        print(f"  Frames: {res['start_frame']} - {res['end_frame']}")
        print(f"  Duration: {res['duration']}")
