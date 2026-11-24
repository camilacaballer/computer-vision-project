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

- Video link: *(to be added)*

To run the notebooks, download the videos and place them in `data/videos/`, without renaming them. This folder is listed in `.gitignore`, so Git ignores its contents:

```
data/videos/
├── IMG_7472.MOV   main clip (day)
├── IMG_7474.MOV   main clip (day)
└── IMG_7479.MOV   hard clip (night)
```

## AI Usage

The use of AI tools during the development of this project will be documented in this section.