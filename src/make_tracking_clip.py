"""Cut the tracking ground-truth window out of LongVideo into a short .mp4 for CVAT.

The original video is only read, never changed. The clip keeps the full
resolution (1080 x 1920) and the original frame rate, so a box drawn in CVAT has
the same pixel coordinates as in the original video.

Frame k of the clip (k = 0, 1, ...) is frame START_FRAME + k of LongVideo.
This offset is saved next to the clip, so the CVAT export (MOT format, frames
numbered from 1) can be aligned with the tracker output in notebook 05.

Usage:  python src/make_tracking_clip.py
"""
import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
VIDEO = ROOT / "data" / "videos" / "LongVideo.MOV"
OUT_DIR = ROOT / "data" / "tracking"
START_S, END_S = 520, 560  # test minutes; 10 crossings, both directions, a group of runners


def main():
    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    start, end = round(START_S * fps), round(END_S * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    ok, frame = cap.read()
    h, w = frame.shape[:2]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"LongVideo_{START_S}-{END_S}s.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = 0
    while ok and start + n < end:
        writer.write(frame)
        n += 1
        ok, frame = cap.read()
    writer.release()
    cap.release()
    info = dict(source="LongVideo.MOV", start_frame=start, n_frames=n, fps=fps,
                start_s=START_S, end_s=END_S, width=w, height=h)
    (OUT_DIR / "clip_info.json").write_text(json.dumps(info, indent=1))
    print(f"Wrote {out_path.relative_to(ROOT)}: {n} frames, {w}x{h}, {fps:.2f} fps, starts at frame {start}")


if __name__ == "__main__":
    main()
