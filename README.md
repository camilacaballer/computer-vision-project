# Computer Vision Project

EPITA – Computer Vision

## Project Overview

The objective of this project is to develop a computer vision pipeline that extracts reliable quantitative measurements from real-world video footage.

## Project Pipeline

- Classical computer vision baseline
- Fine-tuned object detection using YOLO
- Multi-object tracking
- Scene measurement
- Multimodal LLM baseline
- Performance evaluation and error analysis

## Repository Structure

- `data/`: Video footage and extracted frames (stored locally).
- `notebooks/`: Jupyter notebooks for implementation and experimentation.
- `src/`: Reusable Python functions and modules.
- `annotations/`: Ground-truth annotations for training and evaluation.
- `results/`: Evaluation metrics and visualizations.

## Environment Setup

Python 3.11 is recommended.

Create a virtual environment:

```bash
python3.11 -m venv .venv
```

Activate the environment (macOS/Linux):

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Dataset

The dataset will consist of two videos recorded by the team:

- Main clip: Standard recording conditions.
- Hard clip: Challenging recording conditions.

For privacy reasons, the original video footage is **not included in this repository** and is never published. The videos are shared with the teacher through a private OneDrive link:

- Video link (OneDrive, EPITA accounts only): https://epitafr-my.sharepoint.com/:f:/g/personal/sara_garcia-agudelo_epita_fr/IgBFlP03HaCFSLY578kyC_f9ATgB1nOEroQZw4bORUnJbBc?e=jXF9BE

To run the notebooks, download the videos and place them in `data/videos/`, without renaming them. This folder is listed in `.gitignore`, so Git ignores its contents:

```
data/videos/
├── LongVideo.MOV    main clip (day, about 11 min)
└── NightVideo.MOV   hard clip (night, about 3.5 min)
```

## Results

**Question:** how many cyclists, runners and walkers pass along the path, in each direction?

**Ground truth:** `ground_truth/LongVideo.csv`, 71 people counted by hand on the main clip (`LongVideo`, 11 min) with `src/manual_count.py`: 14 cyclists, 49 runners, 8 walkers.

Counts are given as `up / down`. "Abs. error" is the sum of absolute errors over the 6 cells class × direction. "Events" compares each counted person with the hand count (see notebook 01, section 8).

| Method | Cyclists | Runners | Walkers | Total | Abs. error | Events: correct / wrong class / extra / missed |
|---|---|---|---|---|---|---|
| Hand count (ground truth) | 8 / 6 | 24 / 25 | 5 / 3 | 71 | 0 | — |
| Classical baseline (MOG2 + speed) | 12 / 8 | 21 / 26 | 7 / 5 | 79 | 14 | 59 / 11 / 9 / 1 |
| Pretrained YOLO11n + ByteTrack | 4 / 9 | 22 / 16 | 7 / 4 | 62 | 21 | 51 / 11 / 0 / 9 |
| **Fine-tuned YOLO11n + ByteTrack** | **8 / 5** | **23 / 24** | **6 / 4** | **70** | **5** | **67 / 3 / 0 / 1** |
| Multimodal LLM (Gemini 3.1 Flash-Lite) | 0 / 16 | 1 / 48 | 2 / 10 | 77 | 74 | 20 / 4 / 53 / 47 |

## AI Usage

The use of AI tools during the development of this project will be documented in this section.

## Part 3 — Detector and multimodal LLM

### 3A–3B. Pretrained vs fine-tuned YOLO11n (`notebooks/03_detector_finetune.ipynb`)

Both models are YOLO11n (same architecture, 2.6 M parameters). The pretrained one only knows the 80 COCO classes (`person`, `bicycle`, ... but no runner or walker); the fine-tuned one starts from it and is trained on our 150 training frames.

| Setting | Value | Why |
|---|---|---|
| Model | `yolo11n.pt` | Smallest YOLO11: trains on a laptop, runs in real time for the live demo |
| Epochs | 50 | The validation mAP stops improving well before (best epoch: 23) |
| Image size | 640 | People near the counting line stay 30–60 px tall |
| Batch | 16 | Fits in memory on a laptop |
| Best epoch chosen on | val (30 frames, 6:18–8:06) | Never on test |

Results on the **50 test frames** (8:40–11:00, 98 boxes), never used for training or for choosing the epoch:

| Model | Task | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Pretrained YOLO11n (COCO `person`) | find people | 0.878 | 0.867 | 0.930 | 0.741 |
| Fine-tuned YOLO11n (classes merged) | find people | 0.904 | 0.980 | 0.991 | 0.766 |
| Fine-tuned YOLO11n | find people + class | 0.940 | 0.928 | 0.977 | 0.767 |

Per class, fine-tuned: cyclist AP50 1.000 (5 boxes), runner 0.980 (75 boxes), walker 0.951 (18 boxes).

**Observations:**
- The pretrained model cannot be scored on our 3 classes, so both models are also compared on **finding people** (class-agnostic mAP). Fine-tuning mostly raises the **recall** (0.87 → 0.98): seen from above and far away, people do not look like COCO photos.
- The class (runner vs walker vs cyclist), which no speed threshold could separate in Part 1, is learned from the posture: mAP50 0.977.
- The cyclist class has only 5 test boxes, so its AP should be interpreted cautiously (one missed cyclist would cost 20 points).
- A first run on CPU (Sriya) gave mAP50 0.992 / mAP50-95 0.794; the run in the notebook (Apple GPU) gives 0.977 / 0.767. Training on GPU is not bit-exact, and with 150 images this moves the test score by 1–3 points. The weights used everywhere else are `models/yolo11n_finetuned.pt` (shared by link).
- The dataset is small and comes from one clip: the test frames share the camera, the afternoon and some runners doing laps with the training frames, so these scores are an upper bound.

### 3C. Multimodal LLM baseline: Gemini 3.1 Flash-Lite (`notebooks/04_llm_baseline.ipynb`)

The whole main clip is sent to Gemini in 23 windows of 30 s, 60 frames each (2 frames per second), with the counting line and the video time drawn on every frame. The model lists every crossing (time, direction, class) in JSON, scored against the hand count like every other method.

| | Value |
|---|---|
| Counted | 77 people (hand count: 71) |
| Sum of absolute errors, class × direction | **74** |
| Events: correct / wrong class / extra / missed | 20 / 4 / 53 / 47 |
| Ignoring the direction | 47 / 6 / 24 / 18 |
| Time | 349 s of API calls for 11 min of video |
| Cost | US$ 0.37 at paid prices (1.46 M input tokens); free tier used |

**Observations:**
- The totals per class look close to the hand count (49 runners, like the hand count), but only 5 of the 23 windows have the right number of people: the errors cancel over 11 minutes.
- Gemini recognizes the people and their class well on single frames (47 of 71 crossings found within 2 s if the direction is ignored), but answers `down` for 74 of its 77 crossings: it does not follow a person from frame to frame, so it cannot tell the direction, which is half of our question.
- A first test by Sriya on 5 frames (0–9 s) already showed this pattern: the right number of people per frame, with class errors.

**Limitations:** one model, one prompt, 2 frames per second. A larger model or a different prompt could do better on the direction. The results come from one clip, one afternoon, one camera position.

## Part 4 — Tracking and final measure (`notebooks/05_tracking_and_count.ipynb`)

The pipeline is defined once in `src/pipeline.py` (used unchanged for the hard clip):

1. **Detection:** YOLO11n on every frame (`conf = 0.05`, `imgsz = 640`), boxes outside the ROI dropped. The fine-tuned detector uses **class-agnostic NMS**: with the default per-class NMS, one person could keep a `runner` and a `walker` box, which gave 6 double counts.
2. **Tracking:** ByteTrack on the saved boxes.
3. **Counting:** one event per track whose center crosses the line (`LINE_Y = 250` on the 360 × 640 frame), with its direction; class = majority class along the track (fine-tuned), or bicycle-under-person then speed (pretrained).

**Tracker settings**, chosen on the train and val minutes (0–486 s) by changing one setting at a time:

| Setting | Default | Chosen | Why |
|---|---|---|---|
| `match_thresh` | 0.8 | **0.9** | A match needs IoU > 0.1 between the predicted and the new box. Cyclists move 10–20 px per frame for a 50 px box: at 0.5 the tracks break at every frame (613 tracks) |
| `new_track_thresh` | 0.25 | **0.5** | Weak wrong boxes no longer start short tracks (16 tracks under 1 s become 1), with no effect on the count |
| `track_buffer` | 30 | 30 | 1 s; no effect between 15 and 120 frames: people are hidden for less than half a second here |
| `track_high_thresh`, `track_low_thresh` | 0.25, 0.1 | same | No effect on the count |

The count barely depends on the tracker (45 of 48 people right in the tuning minutes for almost every value): what made the difference is the detector. On the **test minutes only** (23 people), the fine-tuned pipeline counts 22 with the right class and direction and nothing extra.

**Tracking metrics (IDF1, MOTA)** on 40 s annotated in CVAT (520–560 s): *pending, see `annotations/TRACKING_GUIDELINES.md`.*

## Hard clip: night (`notebooks/06_hard_clip.ipynb`)

Every method run **once and unchanged** on `NightVideo` (3.5 min, 23.98 fps, after sunset), against a hand count of 43 people (20 cyclists, 11 runners, 12 walkers) made after the pipeline was closed.

| Method | Day: correct (of 71) | Night: correct (of 43) | Night: extra | Night: missed |
|---|---|---|---|---|
| Classical baseline (MOG2 + speed) | 59 (83 %) | 35 (81 %) | 24 | 5 |
| Pretrained YOLO11n + ByteTrack | 51 (72 %) | 4 (9 %) | 0 | 38 |
| **Fine-tuned YOLO11n + ByteTrack** | **67 (94 %)** | **4 (9 %)** | 0 | 33 |
| Multimodal LLM (Gemini) | 20 (28 %) | 17 (40 %) | 17 | 23 |

**Why the fine-tuned pipeline drops:** the **detector** was trained on one bright afternoon. At night, the best box near the line has a median confidence of 0.49 (0.93 by day), and for half of the people it never reaches `new_track_thresh = 0.5`, so no track starts. The few weak detections flicker and the **tracker** breaks them into short tracks that do not cross the line. The classical baseline survives because MOG2 only needs moving pixels, but headlight beams add 24 false events. The LLM's better score at night is an artifact: it answers `down` for every crossing, and more people go down at night.

