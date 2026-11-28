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
| Pretrained YOLO + tracking | *Part 4* | | | | | |
| Fine-tuned YOLO + tracking | *Part 4* | | | | | |
| Multimodal LLM | *Part 3* | | | | | |

## AI Usage

The use of AI tools during the development of this project will be documented in this section.

## Part 3 — Baseline Experiments

This part evaluates different approaches for detecting and classifying cyclists, runners, and walkers in video frames.

### 3A. Pretrained YOLO Baseline

A pretrained YOLOv8n model was evaluated without custom training. Since it was pretrained on the COCO dataset, it does not directly recognize our custom classes (cyclist, runner, walker).

**Observations:**
- The model detected the general `person` class rather than distinguishing runners, walkers, and cyclists.
- On 10 randomly selected training images, it detected 14 objects in total.
- The average detection confidence was **0.574**.
- The detections included 13 persons and 1 car.

This baseline demonstrates the limitations of using a general pretrained object detector for our specific classification task.

### 3B. Custom YOLO Fine-Tuning

YOLO11n was fine-tuned on our custom dataset using the following configuration:

| Parameter | Value |
|---|---|
| Model | YOLO11n |
| Epochs | 50 |
| Image size | 640 × 640 |
| Batch size | 16 |
| Classes | Cyclist, Runner, Walker |

The trained model was evaluated on the held-out test set of 50 images containing 98 labeled instances.

**Test Results:**

| Metric | Score |
|---|---:|
| Precision | 0.959 |
| Recall | 0.933 |
| mAP@50 | 0.992 |
| mAP@50–95 | 0.794 |

**Per-Class mAP@50:**

| Class | mAP@50 |
|---|---:|
| Cyclist | 1.000 |
| Runner | 0.997 |
| Walker | 0.978 |

**Observations:**
- Fine-tuning enabled the model to recognize our three custom classes.
- The model achieved high precision and mAP@50 on the test set.
- Performance was strong across all three classes.
- The cyclist class had very few test examples (5 instances), so its score should be interpreted cautiously.
- The dataset is relatively small, so further testing on a larger and more diverse dataset is needed.

### 3C. Multimodal LLM Baseline — Gemini

Gemini 3.1 Flash Lite was evaluated using five selected frames from the same video sequence.

#### Experiment 1: Unique-Person Counting

Gemini was asked to identify and count unique people across the five frames, avoiding double-counting individuals appearing in multiple frames.

| Class | Count |
|---|---:|
| Cyclists | 0 |
| Runners | 2 |
| Walkers | 0 |
| **Total unique people** | **2** |

Response time: **3.40 seconds**

#### Experiment 2: Per-Frame Counting

Gemini was asked to count each class independently in every frame.

| Frame | Ground Truth Total | Gemini Total | Exact Class Counts? |
|---|---:|---:|---|
| 0000 | 1 | 1 | Yes |
| 0001 | 1 | 1 | Yes |
| 0002 | 2 | 2 | No |
| 0003 | 2 | 2 | No |
| 0009 | 1 | 1 | Yes |

- Total person counts matched ground truth for all 5 frames.
- Exact class counts were correct in 3 out of 5 frames.
- In frames 0002 and 0003, Gemini misclassified one runner as a walker.
- Response time: **160.75 seconds**.

#### Overall Observations

- The fine-tuned YOLO model achieved strong results on the held-out test set for the custom classification task.
- The pretrained YOLO model was limited to generic object categories.
- Gemini correctly estimated total people in the five selected frames but made class-level errors.
- Gemini's unique-person counting result was consistent with the frame-level ground-truth counts, but identity tracking was not independently verified.
- The Gemini experiment was limited to five frames from a single sequence and should not be treated as a comprehensive evaluation.

**Limitations:** The dataset and selected LLM sample are small. Results may not generalize to other environments, lighting conditions, camera angles, or crowd densities.
