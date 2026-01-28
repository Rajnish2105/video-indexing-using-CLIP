from fastapi import FastAPI
from pydantic import BaseModel

from indexer import index_video
from search import search_scenes, search_videos

app = FastAPI()

# ==================== CONFIGURATION ====================

VIDEO_PATH = "./video/video.mp4"
TOP_N_RESULTS = 1
TOP_N_SCENES = 5


class SearchRequest(BaseModel):
    query_text: str
    top_n: int = TOP_N_RESULTS


class SearchResponse(BaseModel):
    results: list


class IndexRequest(BaseModel):
    video_path: str = VIDEO_PATH


# ==================== MAIN EXECUTION ====================


@app.post("/index")
def index(req: IndexRequest):
    video_name = req.video_path
    video_id, scene_ids = index_video(video_name)

    return {"video_id": video_id, "scene_ids": scene_ids}


@app.post("/search-video")
def search_video(req: SearchRequest):
    query = req.query_text

    results = search_videos(query, top_n=TOP_N_RESULTS)

    return {"results": results}

    for i, result in enumerate(results, 1):
        print(f"\nResult {i}:")
        print(f"  Video URI: {result['video_uri']}")
        print(f"  Score: {result['score']:.4f}")
        print(f"  Best matching scene: #{result.get('scene_index', 'N/A')}")
        print(
            f"  Scene timestamp: {result.get('scene_start_time', 'N/A')} - {result.get('scene_end_time', 'N/A')}"
        )
        print(f"  Scene duration: {result.get('scene_duration', 'N/A')}")


@app.post("/search-scene")
def search_scene(req: SearchRequest):
    query = req.query_text

    scene_results = search_scenes(query, top_n=TOP_N_SCENES)

    return {"results": scene_results}
    for i, result in enumerate(scene_results, 1):
        print(f"\nScene {i}:")
        print(f"  Video URI: {result['video_uri']}")
        print(f"  Scene #: {result['scene_index']}")
        print(f"  Score: {result['score']:.4f}")
        print(f"  Timestamp: {result['start_time']} - {result['end_time']}")
        print(f"  Duration: {result['duration']}")
        print(f"  Frames: {result['start_frame']} - {result['end_frame']}")

    print("\n" + "=" * 70)
