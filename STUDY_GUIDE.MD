# Fire and Smoke Detection Study Guide

## Run the prototype

Connect DroidCam and start its preview on Windows. From this project folder, run:

```powershell
python -m pip install opencv-python
python main.py --camera 1
```

Try `--camera 2` or `--camera 0` if Windows assigns a different index. To replay a recorded clip, run `python main.py --video "clip.mp4"`. Press **Q** to exit.

## Read the code in this order

| Stage | Algorithm | What to look for |
| --- | --- | --- |
| 1. Capture and preprocess | Resize frames, convert from BGR to HSV, and blur a grayscale copy | Find these operations inside `run`. The gray copy is used for measuring changes between frames. |
| 2. Segment fire colors | HSV ranges with `inRange` | Read `fire_mask`. Red wraps around the hue scale, so the function combines two ranges. |
| 3. Find regions | Morphological opening and closing, then connected-component labeling | Read `find_regions`. Each connected group gets a bounding box and pixel area. |
| 4. Check fire over time | Absolute frame difference and bounding-box intersection over union (IoU) | An orange region must have enough changing pixels and overlap its previous location for several frames. |
| 5. Check smoke over time | MOG2 background subtraction, low saturation, persistence, and growth | Keep the phone still. MOG2 learns the background during the initial frames. A grayish foreground region must persist and grow before a warning appears. |
| 6. Display and alert | Bounding boxes and a console message when a warning starts | Run with both mask windows open to see which pixels become candidates and when they pass verification. |

## Practice and evaluate

1. Hold a bright orange object still, then move it. Compare the candidate mask and warning in both cases.
2. Replay recorded clips of fire and smoke from a fixed viewpoint. Include ordinary scenes with steam, moving people, and lighting changes.
3. Write down detections, missed events, false alarms, and how long the first warning takes. Adjust one threshold at a time on some clips, then check it on separate clips.
4. Compare the results with and without the frame checks. This shows what the checks contribute beyond color segmentation alone.

The thresholds in [main.py](main.py) are starting values. Frame-count thresholds depend on video frame rate, and smoke already visible during background warm-up can be learned as part of the background.
