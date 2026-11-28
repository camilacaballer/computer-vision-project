# Next Steps

**Question:** How many cyclists, runners and walkers pass along the path, in each direction?
(`down` = towards the bridge, moving down in the image; `up` = away from the bridge, moving up in the image)

**Done so far:** scene and question chosen, two day clips and the night (hard) clip filmed, and the classical baseline in `notebooks/01_classical_baseline.ipynb` (MOG2, contours, a centroid tracker, line counting and classification by speed).

**Rules for everyone**
- Videos stay **out of Git**. Each of us keeps them locally in `data/videos/`, which is listed in `.gitignore`. They are shared through the OneDrive link given in the README.
- **Never** edit the original videos. Use a region of interest (ROI) in code instead of cropping the files.
- The night clip (`NightVideo.MOV`) is **not touched until the end**, and then it is run with no changes.
- Keep notes on how we use AI (prompts, what it wrote, what we changed). The README needs a section on it.
- At the defense, **each of us** must be able to explain every stage, every setting and every number. Read each other's notebooks.

---

## Part 1: Finish the baseline

- [x] **Record a longer day clip.** `LongVideo.MOV` (11 min, about 14 bikes) is now the main clip. Its framing is wider than the first two day clips, so notebook 01 was re-tuned for it (ROI, `LINE_Y = 250`, speed measured near the line, thresholds 65 and 130 px/s). Note that the camera moved slightly at about 368 s and 655 s.
- [x] **Count by hand (ground truth).** Fill in `ground_truth/LongVideo.csv` with one row per person crossing the red line (`LINE_Y = 250`, at about 45 % of the image height from the top):
  ```
  time_s,direction,class
  12.4,down,walker
  ```
  `direction` is `up` or `down`. `class` is `cyclist`, `runner` or `walker`. Use `src/manual_count.py` (keys 1–6, see its help line).
  - First count done by one person: `ground_truth/LongVideo_manual_1.csv` (71 people: 14 cyclists, 49 runners, 8 walkers).
  - Quick check instead of a second full count: a second person re-watches only the ~20 moments where the hand count and the baseline disagree (about 5 min). People missed by both cannot be caught this way: say so in the limits.
- [x] **Re-run notebook 01** on `LongVideo`. Baseline error against the hand count: 79 events for 71 people; 59 correct, 11 wrong class, 9 extra, 1 missed (see the README results table). **Part 1 milestone done.**

## Part 2: Annotated frames, split in time

- [x] **Decide the classes.** Decided: YOLO with 3 classes, `cyclist` (0), `runner` (1), `walker` (2). The pretrained COCO model only knows `person` and `bicycle`, and Part 1 showed that speed does not separate runners from cyclists, so the detector must learn it from the shape. Definitions, box rules and doubtful cases are in [`annotations/GUIDELINES.md`](annotations/GUIDELINES.md): **read it before annotating**. Risk: only 8 walkers in the clip. Fallback: merge runner and walker and separate them by track speed, then compare.
- [x] **Extract frames** (new notebook `02_frames_and_annotation.ipynb`):
  - ~150 **training** frames from the first minutes and ~50 **test** frames from the last minutes, with a gap between them. The split is in time, not random, because neighbouring frames look almost the same and a random split overrates the model.
  - Take about 1 frame per second (not every frame), and keep frames that have people in them.
- [x] **Pre-label** the frames with pretrained YOLO11n, then upload them to CVAT (or Roboflow) and correct the boxes. **Count how many boxes we had to correct**, because the project statement asks for it.
- [x] **Export** the annotations in YOLO format into `annotations/` (this folder goes in Git).

## Part 3: Fine-tuned detector and LLM baseline

- [x] **Pretrained baseline:** YOLO11n (COCO) on the 50 test frames, scored on finding people (class-agnostic, since it has no runner or walker): mAP50 0.930, mAP50-95 0.741, recall 0.867 (notebook `03_detector_finetune.ipynb`).
- [x] **Fine-tune YOLO11n** (notebook `03_detector_finetune.ipynb`): test mAP50 0.977, mAP50-95 0.767 with the 3 classes; recall 0.98 for finding people. Weights in `models/yolo11n_finetuned.pt` (not in Git): **upload them to the OneDrive folder**.
- [x] **Multimodal LLM baseline** (notebook `04_llm_baseline.ipynb`): send frames from the same clip to an LLM (Gemini, GPT or Claude), ask our question, and record:
  - its answer and its error against the hand count
  - the cost (tokens or price)
  - the time it takes
  - how the frames were sampled (e.g. 1 frame per second, or a grid of frames)

## Part 4: Tracking, final measure and hard clip

- [x] **Tracking** (notebook `05_tracking_and_count.ipynb`): use `model.track` with ByteTrack or BoT-SORT. Tune and **justify** the settings (`track_high_thresh`, `match_thresh`, `track_buffer`, ...). For example, people walking in pairs is the case that broke the baseline.
- [x] **Measure:** count each track when it crosses the line, with its direction. Give each track one class by majority vote over its frames.
- [ ] **Tracking ground truth:** annotate 30–60 s as tracks in CVAT (interpolating between key frames), export in MOT format, and score with `motmetrics` (IDF1 and MOTA).
  - With NumPy 2, add `np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)` before importing `motmetrics`.
- [x] **Results table**, one row per method (classical, pretrained YOLO + tracking, fine-tuned YOLO + tracking, LLM), with counts per class and direction, the error against the hand count, the time and the cost.
- [ ] **Error analysis:** show the frames where the pipeline fails and say which stage causes it (detection, tracking, classification or line crossing).
- [ ] **Hard clip** (notebook `06_hard_clip.ipynb`): run everything **unchanged** on `NightVideo.MOV` (night), count it by hand, and explain the drop (bike lights, darkness, groups).

## Hand-in

- [ ] Every notebook is run from top to bottom with its outputs saved.
- [ ] `requirements.txt` is complete (add `ultralytics`, `motmetrics`, and the LLM client we use).
- [ ] The README covers the question, the data, the pipeline, the results table, the error analysis, the limits and our use of AI.
- [ ] The repo is private and shared with the teacher. The video link (and the weights link) is in the README.
- [ ] Defense prep: a 5-min presentation, a live run that works on a laptop, faces blurred in anything we show, and everyone able to explain every part.
