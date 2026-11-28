"""Count by hand the people crossing the red line, one key press per person.

Usage:
    python src/manual_count.py                                  # LongVideo -> ground_truth/LongVideo_manual_1.csv
    python src/manual_count.py --video NightVideo --zoom 1.5    # NightVideo -> ground_truth/NightVideo.csv

The video is only read, never changed. B (brighten) and --zoom only change what
is shown on the screen, to see better at night.
"""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser()
parser.add_argument('--video', default='LongVideo', help='name of the .MOV file in data/videos/')
parser.add_argument('--out', default=None, help='output CSV (default: ground_truth/<video>.csv, or LongVideo_manual_1.csv)')
parser.add_argument('--zoom', type=float, default=1.0, help='window size factor, e.g. 1.5')
ARGS = parser.parse_args()
VIDEO = ROOT / 'data/videos' / f'{ARGS.video}.MOV'
OUTPUT = Path(ARGS.out) if ARGS.out else ROOT / 'ground_truth' / (
    'LongVideo_manual_1.csv' if ARGS.video == 'LongVideo' else f'{ARGS.video}.csv')
SIZE = (360, 640)
BRIGHT_LUT = np.array([255 * (v / 255) ** 0.5 for v in range(256)], np.uint8)  # gamma 0.5: dark pixels much lighter
LINE_Y = 250
KEYS = {'1': ('up', 'walker'), '2': ('up', 'runner'),
        '3': ('up', 'cyclist'), '4': ('down', 'walker'),
        '5': ('down', 'runner'), '6': ('down', 'cyclist')}


def main():
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open {VIDEO}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or total <= 0:
        cap.release()
        raise RuntimeError('Invalid video metadata')
    events = []
    if OUTPUT.exists():
        with OUTPUT.open(newline='') as f:
            events = list(csv.DictReader(f))
    def save():
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        temp = OUTPUT.with_suffix('.tmp')
        with temp.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['time_s', 'direction', 'class'])
            writer.writeheader()
            writer.writerows(sorted(events, key=lambda e: float(e['time_s'])))
        temp.replace(OUTPUT)
    def read_at(index):
        index = max(0, min(total - 1, index))
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f'Cannot read frame {index}')
        return index, frame
    i, frame = read_at(0)
    paused = True
    bright = False
    print(f'Video: {VIDEO.name} ({total} frames, {fps:.2f} fps). Saving to: {OUTPUT}')
    print('1/2/3: up walker/runner/cyclist; 4/5/6: down walker/runner/cyclist')
    print('Space: play/pause; A/D: -/+ 1 second; J/L: -/+ 1 frame; Z: undo; B: brighten on/off; Q: quit')
    print(f'Loaded {len(events)} existing events. Playback starts at the beginning.')
    try:
        while True:
            display = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
            if bright:
                display = cv2.LUT(display, BRIGHT_LUT)
            cv2.line(display, (0, LINE_Y), (SIZE[0]-1, LINE_Y), (0,0,255), 2)
            cv2.rectangle(display, (0,0), (359,48), (0,0,0), -1)
            cv2.putText(display, f'{i/fps:.2f}s | {len(events)} crossings', (8,19), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1)
            cv2.putText(display, 'PAUSED' if paused else 'PLAYING', (8,39), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1)
            if ARGS.zoom != 1:
                display = cv2.resize(display, None, fx=ARGS.zoom, fy=ARGS.zoom, interpolation=cv2.INTER_LINEAR)
            cv2.imshow('Manual count', display)
            key = cv2.waitKey(0 if paused else max(1, round(1000/fps))) & 0xff
            char = chr(key).lower()
            if char == 'q' or key == 27:
                break
            if char in KEYS:
                direction, category = KEYS[char]
                events.append({'time_s': round(i/fps, 1), 'direction': direction, 'class': category})
                save()
                print('Added:', events[-1])
                paused = True
            elif char == 'z':
                if events:
                    print('Removed:', events.pop())
                    save()
                paused = True
            elif char == ' ':
                paused = not paused
            elif char == 'b':
                bright = not bright
            elif char in ('a','d','j','l'):
                offset = {'a': -round(fps), 'd': round(fps), 'j': -1, 'l': 1}[char]
                i, frame = read_at(i + offset)
                paused = True
            if not paused:
                ok, next_frame = cap.read()
                if ok:
                    i += 1
                    frame = next_frame
                else:
                    paused = True
    finally:
        save()
        cap.release()
        cv2.destroyAllWindows()
        print(f'Saved {len(events)} crossings to {OUTPUT}')

if __name__ == '__main__':
    main()
