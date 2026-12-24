"""Extract frames from a video file into the annotation image pool.

Decodes strictly sequentially (never cv2.CAP_PROP_POS_FRAMES seeking) -- an
earlier crop-extraction pass found seeking lands on the wrong frame for some
indices on HEVC/4K sources, silently misaligning annotations.
"""

from pathlib import Path

import cv2

from app.config import IMAGES_DIR


def import_video(video_path: Path, every_nth_frame: int = 25, max_frames: int | None = None) -> list[dict]:
    if every_nth_frame < 1:
        raise ValueError("every_nth_frame must be >= 1")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"could not open video: {video_path}")

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem
    written: list[dict] = []
    frame_idx = 0
    saved_count = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % every_nth_frame == 0:
                filename = f"{stem}_frame{frame_idx:06d}.png"
                out_path = IMAGES_DIR / filename
                if not out_path.exists():
                    cv2.imwrite(str(out_path), frame)
                h, w = frame.shape[:2]
                written.append({
                    "filename": filename,
                    "width": w,
                    "height": h,
                    "video_name": stem,
                    "frame_index": frame_idx,
                })
                saved_count += 1
                if max_frames is not None and saved_count >= max_frames:
                    break
            frame_idx += 1
    finally:
        cap.release()

    return written
