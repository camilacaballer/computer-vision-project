"""Detection + tracking + line counting, shared by notebooks 05 (main clip) and 06 (hard clip).

The pipeline has three stages, kept apart so each one can be inspected and re-run alone:

1. detect_video   YOLO on every frame -> one row per box (no identity yet).
                  Slow (minutes), so the result is saved to a CSV and reused.
2. run_tracker    ByteTrack on the saved boxes -> the same boxes with a track ID.
                  Fast (seconds), so tracker settings can be changed and compared.
3. count_tracks   one event per track that crosses the counting line:
                  time, direction and class.

Coordinates: boxes are in pixels of the original frame (1080 x 1920). The region
of interest (ROI) and the counting line are defined, like in notebook 01, on the
frame resized to 360 x 640, and scaled here by `scale = width / 360`.
"""
from collections import Counter
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

# Same scene geometry as the classical baseline (notebook 01), on the 360 x 640 frame
ROI_360 = np.array([[0, 0], [360, 0], [360, 330], [0, 455]], np.float32)
LINE_Y_360 = 250
SPEED_BAND_360 = 50          # speed measured within 50 px of the line, where the scale is about constant
WALK_MAX, RUN_MAX = 65, 130  # px/s on the 360 x 640 frame, same thresholds as notebook 01
MIN_TRACK_LEN = 5            # frames: shorter tracks are not counted, as in notebook 01

# ByteTrack settings used in this project (see notebook 05, section 3, for why)
TRACKER = dict(track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.5,
               track_buffer=30, match_thresh=0.9, fuse_score=True)


# ---------------------------------------------------------------- 1. detection
def detect_video(model, video, conf=0.05, imgsz=640, device="cpu", batch=32, classes=None, agnostic_nms=False,
                 start_frame=0, end_frame=None):
    """Run the detector on every frame. Returns one row per box and the video info.

    conf=0.05 keeps low-confidence boxes too: ByteTrack uses boxes between
    track_low_thresh and track_high_thresh in its second matching step.
    agnostic_nms=True removes overlapping boxes whatever their class. YOLO's
    default NMS works per class, so one person can keep a `runner` box and a
    `walker` box on top of each other, which become two tracks and two counts.
    start_frame / end_frame: process only this part of the video (the live demo);
    frame numbers in the output stay those of the full video.
    """
    cap = cv2.VideoCapture(str(video))
    info = dict(fps=cap.get(cv2.CAP_PROP_FPS), n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    rows, frames, index = [], [], start_frame
    if start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    def flush():
        for k, r in enumerate(model.predict(frames, imgsz=imgsz, conf=conf, device=device, classes=classes,
                                            agnostic_nms=agnostic_nms, verbose=False)):
            b = r.boxes.cpu().numpy()
            for (cx, cy, w, h), s, c in zip(b.xywh, b.conf, b.cls):
                rows.append((index - len(frames) + k, cx, cy, w, h, s, int(c)))

    while True:
        ok, frame = cap.read()
        if not ok or (end_frame is not None and index >= end_frame):
            break
        frames.append(frame)
        index += 1
        if len(frames) == batch:
            flush()
            frames = []
    if frames:
        flush()
    cap.release()
    if start_frame == 0 and end_frame is None:
        info["n_frames"] = index
    return pd.DataFrame(rows, columns=["frame", "cx", "cy", "w", "h", "conf", "cls"]), info


def in_roi(dets, width):
    """True for boxes whose center is inside the ROI (above the bridge parapet)."""
    roi = ROI_360 * (width / 360)
    return np.array([cv2.pointPolygonTest(roi, (float(x), float(y)), False) >= 0
                     for x, y in zip(dets["cx"], dets["cy"])], bool)


# ---------------------------------------------------------------- 2. tracking
class _Boxes:
    """The minimal 'Results-like' object ByteTrack expects: arrays + boolean indexing."""

    def __init__(self, xywh, conf, cls):
        self.xywh, self.conf, self.cls = xywh, conf, cls

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, mask):
        return _Boxes(self.xywh[mask], self.conf[mask], self.cls[mask])


def run_tracker(dets, n_frames, first_frame=0, **settings):
    """ByteTrack on saved detections. Returns one row per tracked box, with its track ID.

    Every frame is passed to the tracker, also the frames with no box, so that a
    lost track ages and is removed after `track_buffer` frames.
    Frames first_frame ... n_frames - 1 are tracked (first_frame > 0 for a part of the video).
    """
    from ultralytics.trackers.byte_tracker import BYTETracker

    tracker = BYTETracker(SimpleNamespace(**{**TRACKER, **settings}))
    by_frame = {f: g for f, g in dets.groupby("frame")}
    empty = _Boxes(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32))
    out = []
    for f in range(first_frame, n_frames):
        g = by_frame.get(f)
        boxes = empty if g is None else _Boxes(g[["cx", "cy", "w", "h"]].to_numpy(np.float32),
                                                g["conf"].to_numpy(np.float32), g["cls"].to_numpy(np.float32))
        for x1, y1, x2, y2, tid, score, cls, idx in tracker.update(boxes):
            out.append((f, int(tid), x1, y1, x2, y2, score, int(cls)))
    return pd.DataFrame(out, columns=["frame", "id", "x1", "y1", "x2", "y2", "score", "cls"])


# ---------------------------------------------------------------- 3. counting
def track_speed(t, scale, fps, line_y):
    """Median speed in px/s on the 360 x 640 frame, measured near the line (as in notebook 01)."""
    cy = (t["y1"] + t["y2"]).to_numpy() / 2 / scale
    cx = (t["x1"] + t["x2"]).to_numpy() / 2 / scale
    f = t["frame"].to_numpy()
    near = np.abs(cy - line_y / scale) < SPEED_BAND_360
    if near.sum() >= 3:
        cx, cy, f = cx[near], cy[near], f[near]
    if len(f) < 2:
        return 0.0
    steps = np.hypot(np.diff(cx), np.diff(cy)) / np.maximum(np.diff(f), 1)
    return float(np.median(steps) * fps)


def speed_class(speed):
    return "walker" if speed < WALK_MAX else "runner" if speed < RUN_MAX else "cyclist"


def count_tracks(tracks, fps, width, class_of):
    """One event per track whose center crosses the counting line.

    class_of(track_rows, speed) -> class name. The direction is "down" if the
    center moves down in the image (toward the bridge), "up" otherwise.
    """
    scale = width / 360
    line_y = LINE_Y_360 * scale
    events = []
    for tid, t in tracks.sort_values("frame").groupby("id"):
        if len(t) < MIN_TRACK_LEN:
            continue
        cy = ((t["y1"] + t["y2"]) / 2).to_numpy()
        side = np.sign(cy - line_y)
        cross = np.flatnonzero((side[:-1] * side[1:] <= 0) & (cy[:-1] != cy[1:]))
        if len(cross) == 0:
            continue
        k = cross[0]
        speed = track_speed(t, scale, fps, line_y)
        events.append(dict(id=tid, time_s=round(t["frame"].iloc[k + 1] / fps, 1),
                           direction="down" if cy[k + 1] > cy[k] else "up",
                           speed_px_s=round(speed, 1), frames=len(t), **{"class": class_of(t, speed)}))
    return pd.DataFrame(events, columns=["id", "time_s", "direction", "speed_px_s", "frames", "class"])


def majority_class(names):
    """class_of for the fine-tuned detector: the class seen most often along the track."""
    return lambda t, speed: Counter(t["cls"].map(names)).most_common(1)[0][0]


def coco_class(bikes, min_share=0.3):
    """class_of for the pretrained COCO detector, which has no runner or walker.

    A person track is a cyclist if a `bicycle` box overlaps it in at least
    `min_share` of its frames; otherwise runner or walker by speed (as in notebook 01).
    `bikes` holds the bicycle detections (frame, cx, cy, w, h).
    """
    bikes_by_frame = {f: g[["cx", "cy", "w", "h"]].to_numpy() for f, g in bikes.groupby("frame")}

    def overlaps(row):
        b = bikes_by_frame.get(row.frame)
        if b is None:
            return False
        bx1, by1, bx2, by2 = b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
        iw = np.clip(np.minimum(row.x2, bx2) - np.maximum(row.x1, bx1), 0, None)
        ih = np.clip(np.minimum(row.y2, by2) - np.maximum(row.y1, by1), 0, None)
        return bool(((iw * ih) / (b[:, 2] * b[:, 3]) > 0.3).any())  # 30 % of the bike box under the person box

    def class_of(t, speed):
        share = np.mean([overlaps(r) for r in t.itertuples()])
        return "cyclist" if share >= min_share else speed_class(speed)

    return class_of
