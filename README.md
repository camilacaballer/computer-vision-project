# Counting cyclists, runners and walkers on a path

EPITA · Computer Vision · Course project

We filmed a pedestrian and cycling path from a bridge and built a pipeline that answers a measured question about it. **By day, the final pipeline (fine-tuned YOLO11n + ByteTrack) counts 67 of the 71 people with the right class and direction, against 59 for the classical baseline and 20 for a multimodal LLM. At night, unchanged, it falls to 4 of 43**: the detector, trained on one afternoon, no longer sees the people.

## 1 · Question and scene

**Question:** *how many cyclists, runners and walkers pass along the path, in each direction?*

- **Scene:** a path filmed from above, from a bridge, with a phone kept still: an asphalt lane in the middle, a cobbled sidewalk on the left, a strip of cobbles and grass on the right. The bottom of the image is the bridge parapet, excluded with a region of interest (ROI).
- **Directions:** `down` = toward the bridge (moving down in the image), `up` = away from the bridge (moving up in the image).
- **Why this question:** a pretrained detector (COCO) finds `person` and `bicycle` but cannot tell a **runner** from a **walker**, and speed alone cannot either (Part 1). The question needs a detector trained on our own frames.
- **Privacy:** filmed from above, so faces are barely visible. The videos are not in this repository and are never published. Faces are blurred in anything shown at the defense.

## 2 · Data

### Clips

| Clip | Role | Length | Frames | fps | Hand count |
|---|---|---|---|---|---|
| `LongVideo.MOV` | main clip (day, overcast afternoon) | 11 min 16 s | 20,266 | 29.98 | **71 people**: 14 cyclists (8 up / 6 down), 49 runners (24 / 25), 8 walkers (5 / 3) |
| `NightVideo.MOV` | hard clip (after sunset), kept aside until the end | 3 min 28 s | 4,996 | 23.98 | **43 people**: 20 cyclists (4 / 16), 11 runners (6 / 5), 12 walkers (5 / 7) |

Both clips: iPhone, HEVC, 1080 × 1920 portrait (OpenCV applies the rotation stored in the file), same balcony and about the same framing. The camera was bumped twice in the main clip (at about 368 s and 655 s, shift of about 8 px). Two shorter day clips filmed first had a closer framing and too few cyclists; they are not used.

### Ground truth (in this repository)

| What | File | How it was made |
|---|---|---|
| Hand count, main clip | `ground_truth/LongVideo.csv` | one row per person crossing the counting line (`time_s`, `direction`, `class`), with `src/manual_count.py`, by one person |
| Hand count, hard clip | `ground_truth/NightVideo.csv` | same tool and rules, by one person, after the pipeline was closed |
| Detection labels | `annotations/labels/{train,val,test}/` (YOLO format), `annotations/*_corrected.xml` (CVAT) | 230 frames, pre-labeled by the pretrained YOLO, corrected in CVAT following `annotations/GUIDELINES.md` |
| Tracking ground truth | `annotations/tracking/LongVideo_520-560s_mot.zip` (MOT 1.1) | 40 s (520–560 s, test minutes, 11 people) annotated as tracks in CVAT, following `annotations/TRACKING_GUIDELINES.md` |

**Split in time** for the detector (frames next to each other look almost the same, so a random split would overrate the model):

| Split | Minutes of the main clip | Frames | Boxes (cyclist / runner / walker) |
|---|---|---|---|
| train | 0:00–5:40 | 150 | 201 (26 / 108 / 67) |
| val | 6:18–8:06 | 30 | 61 (14 / 19 / 28) |
| test | 8:40–11:00 | 50 | 98 (5 / 75 / 18) |

Pre-label corrections (`annotations/correction_statistics.csv`): of 357 boxes proposed by the pretrained YOLO, 15 were added, 12 deleted and 25 resized; every class was set by hand, since COCO has no runner or walker.

### Files shared by link (not in Git)

Videos, images and weights are shared in a private OneDrive folder (EPITA accounts only): https://epitafr-my.sharepoint.com/:f:/g/personal/sara_garcia-agudelo_epita_fr/IgBFlP03HaCFSLY578kyC_f9ATgB1nOEroQZw4bORUnJbBc?e=jXF9BE

Download them and put each one here, without renaming (all these paths are in `.gitignore`):

| File in the OneDrive folder | Put it in | Needed by |
|---|---|---|
| `LongVideo.MOV`, `NightVideo.MOV` | `data/videos/` | every notebook |
| `yolo11n_finetuned.pt` | `models/` | notebooks 05 and 06 (notebook 03 trains it again if it is missing, about 8 min on a GPU) |
| `dataset.zip` | unzip at the root of the repository, which gives `dataset/images/` and `dataset/labels/` | notebook 03 |
| `tracking/` | `data/tracking/` (or run `python src/make_tracking_clip.py`) | CVAT annotation of the tracks |

The pretrained weights `yolo11n.pt` are downloaded automatically by Ultralytics into `models/` the first time.

## 3 · How to run

Tested with Python 3.13 on macOS (Apple M3).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name cv-project --display-name "Python (cv-project)"
```

Open the notebooks with the kernel **Python (cv-project)**. OpenCV is pinned (`opencv-python==4.13.0.92`): MOG2 gives slightly different masks across OpenCV versions, which changes the classical baseline's numbers.

Notebook 04 calls the Gemini API. Put the key in a file `.env` at the root of the repository (ignored by Git), as one line: `GEMINI_API_KEY=...`. The answers are stored in `results/`, so without a key the notebook still runs from the stored answers.

| Notebook | What it does | Time the first time | Saved in `results/` |
|---|---|---|---|
| `01_classical_baseline` | MOG2 + contours + centroid tracker + line count + class by speed | ~2 min | `baseline_events_main.csv`, `baseline_counts_main.csv` |
| `02_frames_and_annotation` | frame extraction with the split in time, pre-labels, correction statistics | — (only to rebuild the dataset) | `annotations/` |
| `03_detector_finetune` | pretrained vs fine-tuned YOLO11n, mAP on the test frames | ~10 min (training skipped if `models/yolo11n_finetuned.pt` exists) | `detection_map_test.csv` |
| `04_llm_baseline` | Gemini on the whole main clip: error, cost, time | ~7 min of API calls (seconds from the stored answers) | `llm_responses.json`, `llm_events_main.csv` |
| `05_tracking_and_count` | detection + ByteTrack + line count, tracker settings, results table, IDF1 / MOTA | ~8 min (1 min from the stored detections) | `detections_*_LongVideo.csv.gz`, `tracking_events_*_main.csv`, `results_table_main.csv` |
| `06_hard_clip` | every method, unchanged, on the night clip; why it drops | ~5 min (seconds from the stored results) | `*_night.csv`, `results_table_night.csv` |
| `07_live_demo` | **live run** of detection + tracking + counting on a chosen part of a clip, annotated video with blurred faces, count against the hand count, tracker variants | ~30 s for 40 s of video | `demo/*.mp4` (not in Git) |

The shared code is in `src/`: `pipeline.py` (detection, tracking, counting), `evaluation.py` (scoring against the hand count, IDF1 / MOTA), `manual_count.py` (hand count tool), `make_tracking_clip.py`.

## 4 · Pipeline

Every method counts the people who cross the same horizontal **counting line** (`LINE_Y = 250` on the frame resized to 360 × 640), inside the same ROI, and gives each one a direction and a class.

### Classical baseline (notebook 01)

Resize to 360 × 640 → ROI → Gaussian blur 5 × 5 → **MOG2** background subtraction (`history = 300` frames, `varThreshold = 25`) → threshold 200 to drop shadows → opening and 2 dilations (5 × 5 ellipse) → contours with area > 150 px → nearest-neighbour **centroid tracker** (35 px, 8 frames lost at most) → count on the line → **class by speed**, measured within 50 px of the line: walker < 65 px/s ≤ runner < 130 px/s ≤ cyclist. Speed is measured near the line only because, seen from above at an angle, everyone moves fewer pixels far away.

### Detector (notebook 03)

**YOLO11n** (2.6 M parameters), starting from the COCO weights (transfer learning) and trained on our 150 frames with 3 classes, `cyclist`, `runner`, `walker`: 50 epochs, image size 640, batch 16, best epoch chosen on val (epoch 23).

### Final pipeline: detection → tracking → counting (notebook 05, `src/pipeline.py`)

1. **Detection** on every frame: `conf = 0.05` (ByteTrack also uses weak boxes), boxes outside the ROI dropped, **class-agnostic NMS**: with YOLO's default per-class NMS one person could keep a `runner` and a `walker` box, which gave 6 double counts.
2. **Tracking** with **ByteTrack** (Kalman prediction, then matching by IoU, first with the confident boxes and then with the weak ones). Settings chosen on the train and val minutes only, changing one at a time:

   | Setting | Default | Chosen | Why |
   |---|---|---|---|
   | `match_thresh` | 0.8 | **0.9** | a match needs IoU > 0.1: a cyclist moves 10–20 px per frame for a 50 px box; at 0.5 the tracks break at every frame (613 tracks) |
   | `new_track_thresh` | 0.25 | **0.5** | weak wrong boxes no longer start short tracks (16 tracks under 1 s → 1), no effect on the count |
   | `track_buffer` | 30 | 30 | 1 s; no effect between 15 and 120 frames: people are hidden for less than half a second |
   | `track_high_thresh`, `track_low_thresh` | 0.25, 0.1 | same | no effect on the count |

3. **Counting:** one event per track whose box center crosses the line (tracks shorter than 5 frames ignored), with its direction, and the **class seen most often** along the track.

The **pretrained** version uses the same tracker on the COCO `person` boxes; a track is a cyclist if a `bicycle` box lies under it in at least 30 % of its frames, otherwise runner or walker by the speed thresholds of the baseline.

### Multimodal LLM baseline (notebook 04)

**Gemini 3.1 Flash-Lite**, no training. The clip is cut into windows of 30 s; each window is sent as 60 frames (2 per second), with the counting line and the video time drawn on each frame, and the prompt asks for every crossing (time, direction, class) as JSON (`temperature = 0`).

### How every method is scored (`src/evaluation.py`)

Each counted event is matched to a hand-counted person with the **same direction**, crossing within **0.5 s** (2 s for the LLM, which reads the time on frames 0.5 s apart). Each event ends in one case: **correct**, **wrong class**, **extra** (counted but nobody there) or **missed** (a person not counted). "Abs. error" is the sum of the absolute errors of the 6 counts class × direction: errors in opposite directions do not cancel in it, but they do in the total.

## 5 · Results

### Final measure, main clip (71 people)

Counts are `up / down`.

| Method | Cyclists | Runners | Walkers | Total | Abs. error | Correct / wrong class / extra / missed |
|---|---|---|---|---|---|---|
| Hand count (ground truth) | 8 / 6 | 24 / 25 | 5 / 3 | 71 | 0 | — |
| Classical baseline (MOG2 + speed) | 12 / 8 | 21 / 26 | 7 / 5 | 79 | 14 | 59 / 11 / 9 / 1 |
| Pretrained YOLO11n + ByteTrack | 4 / 9 | 22 / 16 | 7 / 4 | 62 | 21 | 51 / 11 / 0 / 9 |
| **Fine-tuned YOLO11n + ByteTrack** | **8 / 5** | **23 / 24** | **6 / 4** | **70** | **5** | **67 / 3 / 0 / 1** |
| Multimodal LLM (Gemini 3.1 Flash-Lite) | 0 / 16 | 1 / 48 | 2 / 10 | 77 | 74 | 20 / 4 / 53 / 47 |

On the **test minutes only** (after 486 s, 23 people, never used to train the detector or to choose the tracker settings): fine-tuned pipeline 22 correct / 0 / 0 / 1 (abs. error 1), pretrained 17 / 4 / 0 / 2, classical 17 / 6 / 3 / 0, LLM 4 / 1 / 14 / 18.

### Detection, 50 test frames (98 boxes)

| Model | Task | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Pretrained YOLO11n (COCO `person`) | find people | 0.878 | 0.867 | 0.930 | 0.741 |
| Fine-tuned YOLO11n (classes merged) | find people | 0.904 | 0.980 | 0.991 | 0.766 |
| Fine-tuned YOLO11n | find people + class | 0.940 | 0.928 | 0.977 | 0.767 |

Per class (fine-tuned): cyclist AP50 1.000 (5 boxes only), runner 0.980, walker 0.951. The pretrained model has no runner or walker class, so both models are also compared on finding people whatever their class. A first training run on CPU gave mAP50 0.992 / mAP50-95 0.794 on the same frames: training on a GPU is not bit-exact, and with 150 images this moves the test score by 1–3 points. The weights used everywhere are the shared `yolo11n_finetuned.pt`.

### Tracking, 40 s annotated (520–560 s)

11 people, 2,735 true boxes, annotated in CVAT; a tracked box matches a true box if IoU ≥ 0.5.

| Detector + ByteTrack | IDF1 | MOTA | ID switches | Missed boxes | False boxes |
|---|---|---|---|---|---|
| Pretrained | 0.800 | 0.646 | 0 | 798 | 170 |
| **Fine-tuned** | **0.883** | **0.775** | **0** | 409 | 206 |

The tracker never swaps two people (0 ID switches, including two runners crossing in opposite directions at 537 s and a group at 548 s). The scores are lowered by **missed boxes**: 309 of the fine-tuned model's 409 are at the top of the frame, where people are 15–20 px tall; near the counting line only 18 are missed. IDF1 is higher than MOTA because identities are kept while far boxes are missed.

### Hard clip, run once and unchanged (43 people)

| Method | Day: correct (of 71) | Night: correct (of 43) | Night: extra | Night: missed |
|---|---|---|---|---|
| Classical baseline (MOG2 + speed) | 59 (83 %) | 35 (81 %) | 24 | 5 |
| Pretrained YOLO11n + ByteTrack | 51 (72 %) | 4 (9 %) | 0 | 38 |
| **Fine-tuned YOLO11n + ByteTrack** | **67 (94 %)** | **4 (9 %)** | 0 | 33 |
| Multimodal LLM (Gemini) | 20 (28 %) | 17 (40 %) | 17 | 23 |

### Cost and time (11 min of video)

| Method | Time | Cost |
|---|---|---|
| Classical baseline | ~1.5 min on a laptop CPU | 0 |
| Fine-tuned YOLO11n + ByteTrack | ~3.5 min detection on a laptop GPU (Apple M3; about twice on CPU) + 5 s tracking | 0 (training: ~8 min on the same GPU, once) |
| Multimodal LLM | 6 min of API calls (23 calls, 1.46 M input tokens) | US$ 0.37 at paid prices (US$ 0.25 / 1.50 per million input / output tokens); the free tier was used |

## 6 · Error analysis

Which stage causes each error of the final measure:

| Method | Error | Stage | Example frames |
|---|---|---|---|
| Fine-tuned pipeline, day | 3 people counted as `walker` (a runner, a cyclist, a runner) | **detection** (class of the boxes) | 296.6 s, 384.9 s, 454.9 s |
| Fine-tuned pipeline, day | 1 walker not counted | **counting rule**: the same walker crosses up at 535.4 s, turns back and crosses down at 570.6 s in the same track, and a track is counted once | 570.6 s |
| Pretrained pipeline, day | 9 people missed, 5 of them cyclists | **detection**: only weak `person` boxes (confidence 0.10–0.22), below `new_track_thresh`, so no track starts. Seen from above, a rider on a bike does not look like a COCO person | e.g. 213.9 s, 432.7 s, 638.5 s |
| Pretrained pipeline, day | 8 cyclists counted as runners, 5 runners as walkers | **classification rules**: very few `bicycle` boxes (~230 in 11 min), then the speed thresholds | — |
| Classical baseline, day | 9 extra events | **background subtraction**: the camera moved (369.0 s, 369.1 s, 384.1 s, 656.0–656.3 s) and empty moving blobs (50.0 s, 50.7 s) | 369 s, 656 s |
| Classical baseline, day | 11 wrong classes | **classification by speed**: near the line, runners move at 60–145 px/s and cyclists at 105–240 px/s; no threshold separates them | 54.7 s, 427.2 s, 548.9 s |
| Classical baseline, day | 1 missed | **MOG2 warm-up**: the first 60 frames are not counted | 1.0 s |
| LLM, day | 74 of its 77 crossings answered `down` | **no motion across frames**: it recognizes people and their class on single frames (47 of 71 found if the direction is ignored) but does not follow them to know the direction | — |
| LLM, day | total close to the truth (77 vs 71) | **errors that cancel**: only 5 of the 23 windows of 30 s have the right number of people | — |
| Fine-tuned pipeline, night | 33 of 43 missed | **detection**, then tracking: the best box near the line has a median confidence of 0.49 (0.93 by day); for half of the people it never reaches 0.5, so no track starts, and the few weak boxes flicker and give short tracks that do not cross the line | e.g. 14.6 s, 61.9 s, 153.6 s |
| Classical baseline, night | 24 extra events | **background subtraction**: the beam of the bike headlights moving on the asphalt | — |

**Which number to trust.** mAP50 is near 1 for both detectors and no longer separates them; recall (0.87 → 0.98) and the count say more. IDF1 (0.88) shows that the tracker is not the weak stage: it scores every frame, far away included, while the count only needs each person near the line. The total count hides errors that cancel (the LLM's total is close to the truth while it gets most events wrong), so the results are given event by event. The test-minutes rows are the fairest comparison, but with 23 people one error moves them by 4 points.

## 7 · Limits

- **One clip, one afternoon, one camera position.** The detector, the ROI, the line and the thresholds were tuned on it; the night clip shows how much this matters (94 % → 9 %). Training frames from other lights (night, sun, rain) would be the fix.
- **Small and unbalanced test set**: 5 cyclist boxes; runners are 75 of 98 boxes. Some runners do laps and appear in both the training and the test minutes.
- **The hand counts were made by one person each.** The night count is less certain (dark, people partly visible at the edge, e.g. 182.3 s).
- **A track is counted once**: a person who turns back on the line is counted once (570.6 s).
- **Speeds are in pixels per second**, valid for this framing only (classical baseline and pretrained pipeline).
- **LLM baseline**: one model (the cheapest of the Gemini 3.1 family), one prompt, 2 frames per second; a larger model or a different prompt might find the direction.
- **Training is not exactly reproducible on a GPU**: results move by 1–3 mAP points between runs; the shared weights fix the numbers of this report.

## 8 · How we used AI

We used generative AI as a coding assistant, as the project allows:

- **Claude Code** (Anthropic): to write some of the code and debug (notebooks 01 and 03–06, the modules in `src/`), to write the annotation guidelines and to fix the redaction of parts from this README.
- **ChatGPT** (OpenAI): to fix errors in our code and to answer specific questions on how to use CVAT (annotating boxes and tracks, export formats).

**What we did ourselves:** the scene, the question and the filming; the class definitions; the base code and notebooks structures; the hand counts of both clips; the CVAT annotations; and the decisions (the classes, the split in time, the counting line, which clip is the hard clip, when to run it).

**How we checked the AI's work:** every notebook was run from top to bottom and its outputs, galleries and frames were looked at, not only the final numbers. Several first choices of the assistant were wrong and were corrected after looking at the results:

- the speed was measured over the whole track, which made every cyclist look slow because of the perspective; it is now measured near the line;
- the classical baseline gave different numbers on two computers because of two OpenCV versions; the version is now pinned;
- the LLM was first scored with the same time tolerance as the other methods, which was unfair since it reads the time on frames 0.5 s apart;
- the first tracking run counted 6 people twice, because of YOLO's per-class NMS; the detector now uses class-agnostic NMS.

Gemini 3.1 Flash-Lite is also one of the evaluated methods (notebook 04): that use is part of the results, not of the development.

## 9 · Repository structure

```
README.md, requirements.txt, NEXT_STEPS.md
notebooks/      01–07, run from top to bottom with their outputs
src/            pipeline.py, evaluation.py, manual_count.py, make_tracking_clip.py
ground_truth/   hand counts (LongVideo.csv, NightVideo.csv)
annotations/    detection labels (YOLO + CVAT), guidelines, tracking ground truth
results/        every method's events, detections, tables, LLM answers
data/           videos and tracking clip (not in Git); data/tracking/clip_info.json is versioned
models/         weights (not in Git, shared by link)
dataset/        training images (not in Git, shared by link)
```
