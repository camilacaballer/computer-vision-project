# Annotation guidelines

Read this before annotating. If all three of us follow the same rules, the boxes are consistent and the detector learns one definition of each class.

## Classes

The detector has 3 classes, the ones the question asks about:

| ID | Class | Definition |
|---|---|---|
| 0 | `cyclist` | A person **riding** a wheeled vehicle: bicycle, e-bike, e-scooter. The vehicle and the rider are **one** object. |
| 1 | `runner` | A person **running**: a running gait, with long strides, bent arms, and a moment where both feet are off the ground. A slow jog is still a runner. |
| 2 | `walker` | A person **walking**: at least one foot always on the ground. People walking a dog, pushing a stroller or walking a bike also count as walkers. |

**Why 3 classes, and not `person` + `bicycle` like COCO.** The question asks for cyclists, runners and walkers. The pretrained model has no notion of runner vs walker, and the classical baseline showed that speed alone does not separate runners from cyclists (they overlap between 105 and 145 px/s). The detector has to learn it from the shape: the bike under the person, and the posture of the body.

**Known risk.** There are few walkers (8 of 71 people in the hand count). If the detector learns them badly, the fallback is to merge `runner` and `walker` and separate them by the speed of the track, and to compare both options.

## How to draw the boxes

- **One box per person.** Two people side by side get two boxes, even if they touch.
- **Cyclist:** one box around the rider **and** the vehicle together. Never a separate box for the bike.
- **Tight box** around everything that is visible: head to feet (or to the wheels). Include the arms and legs as they are in that frame.
- **Partly hidden** (by another person, or cut by the edge of the frame): box only the visible part, and annotate it if at least about half the person is visible.
- **Only inside the path area**, above the bridge parapet (the region where we count). Nothing on the parapet.
- **Far away, at the top of the frame:** annotate every person you can see. A person left without a box is taught to the model as background, which hurts more than a small box. If the class cannot be told in that frame, play the video a few seconds forward or back (or use the class in `ground_truth/LongVideo.csv` for the same person) and use that class.
- **Not a person:** birds, leaves, shadows and reflections get no box.

## Doubtful cases

| Case | Rule |
|---|---|
| Fast walk or very slow jog | Look at the gait over a few frames: both feet off the ground at some point → `runner` |
| Person pushing a bike | `walker` |
| E-scooter or skateboard | `cyclist` |
| Child on a bike | `cyclist` |
| A group of runners overlapping | One box per person, as well as you can |

## Counting the corrections

Frames are pre-labeled by the pretrained YOLO (COCO classes `person` and `bicycle`). The project statement asks us to report how many boxes we had to correct. **Do not** delete the pre-labels and redraw them from scratch: fix them, so the comparison between the pre-labels and the final export is meaningful. Notebook 02 then counts the moved, deleted and added boxes.
