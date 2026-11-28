# Tracking ground truth: guidelines (Part 4)

This ground truth measures the **tracker**, not the detector: the question is whether each person keeps **the same ID** from the frame where they appear to the frame where they leave. It is scored with **IDF1** and **MOTA** in notebook 05.

The classes and the box rules are the same as in [`GUIDELINES.md`](GUIDELINES.md). Read that first.

## The clip

| | |
|---|---|
| File | `data/tracking/LongVideo_520-560s.mp4` (not in Git) |
| Source | `LongVideo.MOV`, from 520 s to 560 s (40 s, 1199 frames, 29.98 fps, 1080 × 1920) |
| Offset | frame 1 of the clip in CVAT = frame 15587 of `LongVideo` (saved in `data/tracking/clip_info.json`) |
| Why this window | It is in the **test** minutes (the detector never saw it), and it has 10 crossings in both directions, including two people crossing at the same time in opposite directions (537 s) and a group of runners side by side (548–549 s), which are the hard cases for a tracker |

To create the clip on your computer (after `git pull`, with `LongVideo.MOV` in `data/videos/`):

```bash
python src/make_tracking_clip.py
```

The original video is only read, never changed.

## In CVAT, step by step

1. **Create a task** (not a project): name `LongVideo 520-560s tracks`.
2. **Labels:** `cyclist`, `runner`, `walker` (same names as the detector).
3. **Upload** `LongVideo_520-560s.mp4`. Leave the advanced settings at their defaults (do **not** set a frame step: we need every frame).
4. Open the job. For each person:
   1. Choose the label, then **Track** (not Shape) and the rectangle tool.
   2. Draw the box on the **first frame** where the person is visible above the parapet.
   3. Move forward about **10 frames** (`V` or the arrows), and drag or resize the box to fit the person again. That frame becomes a **key frame**, and CVAT **interpolates** the box on the frames in between.
   4. Repeat until the person leaves. Check the interpolated frames when the person changes speed or direction, and add a key frame where the box drifts.
   5. On the first frame where the person is gone (out of the image, or below the parapet line), press **Outside** (`O`). This ends the track.
5. **One track per person for the whole clip.** If a person is fully hidden for a few frames (behind another runner) and comes back, keep the **same** track: press Outside when they disappear and switch it off again when they come back. Never start a new track for someone who already has one.
6. **Partly hidden:** keep the box on the visible part and tick **Occluded**.

## What to annotate

- **Everyone** visible above the parapet, from the moment they enter the image, however small they are at the top of the frame. A person missing from the ground truth makes the tracker look wrong when it is right. The evaluation code applies the same region and minimum size to both the ground truth and the tracker, so nothing needs to be cut by hand.
- People who do **not** cross the red line are annotated too (someone standing, someone who turns back): IDF1 and MOTA score every person in the image, not only the counted ones.
- Cyclist: one box around the rider **and** the bike, as in the detection labels.

## Export

**Menu → Export task dataset → format `MOT 1.1`**, with images **not** included. Save the zip as:

```
annotations/tracking/LongVideo_520-560s_mot.zip
```

It contains `gt/gt.txt`: one line per box, `frame, id, x, y, width, height, ...`, with frames numbered from 1. That file goes in Git.

## How long it takes

About 12–15 people appear in the 40 s. With a key frame every 10 frames, a person crossing in 5 s needs about 15 key frames, so expect **1–2 hours** in total.
