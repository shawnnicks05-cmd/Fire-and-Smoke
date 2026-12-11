# Fire and Smoke Detection Study Guide

## Run the prototype

Start the phone's camera stream. From this project folder, run:

```powershell
python -m pip install opencv-python
python main.py
```

`main.py` and `data_capture.py` use the same phone URL and orientation from [camera_config.py](camera_config.py). Open the phone's streaming app before running either script. To use a Windows camera device, pass `--camera 0` or the index assigned to it. To replay a recorded clip, run `python main.py --video "clip.mp4"`. Press **Q** to exit.

## First dataset exercise — fire detection

### 1. Collect three tuning clips

Put these clips in `datasets/tuning/`. Use existing footage for the two fire clips and keep the camera viewpoint steady where possible.

| Clip | What to collect | Expected fire warning |
| --- | --- | --- |
| `fire_small_01` | A small visible flame | Yes |
| `fire_large_01` | A larger visible flame with room around it | Yes |
| `normal_orange_01` | A moving orange object or a warm light in a scene without fire | No |

For the ordinary clip, run `python data_capture.py`, enter `normal_orange_01`, choose `normal`, and click **Start Recording** in the preview. Use the saved AVI for evaluation. For each fire clip, write down when the flame first becomes visible.

### 2. Run the detector and save your baseline

```powershell
python main.py --video "datasets/tuning/fire_small_01.mp4" --evaluate
python main.py --video "datasets/tuning/fire_large_01.mp4" --evaluate
python main.py --video "datasets/tuning/normal_orange_01.avi" --evaluate
```

Match each filename and extension to your actual clip. For this exercise, record the **Possible fire** result.

| Clip | Fire first visible | First fire warning | Result |
| --- | --- | --- | --- |
| Small flame | ___ s | ___ s or none | ___ |
| Larger flame | ___ s | ___ s or none | ___ |
| Ordinary scene | Absent | ___ s or none | ___ |

A warning while fire is visible counts as a detection. If fire is visible throughout the test interval and no warning occurs in that interval, record a miss. A warning before fire appears or on the ordinary clip is a false alarm. For a detection, subtract the time fire first becomes visible from the warning time to estimate the delay. If the first reported warning is a false alarm, use the preview to check whether there is also a warning after the fire appears.

### 3. Use the preview to diagnose mistakes

Replay a problem clip without `--evaluate` and watch the **Fire candidates** window.

- **The small flame barely appears in the mask.** Study the HSV ranges in `fire_mask`.
- **The mask shows the flame but no box appears.** Check `MIN_FIRE_AREA`, frame differencing, and whether a candidate stays in roughly the same place for enough frames.
- **The orange object gets a box.** Compare its motion and persistence with those of the flame. Keep this clip as a false-alarm example when testing changes.

Change one threshold at a time and rerun all three clips. Record whether the change fixes a miss, introduces a false alarm, or delays a warning.

### 4. Test on separate recordings

Your first milestone is a warning on both fire clips and no warning on the ordinary clip. Then use separate recordings in `datasets/test/` to see whether the same settings work on examples you did not tune on. Keep clips and images from the same recording together. This small exercise gives you a baseline for the later smoke dataset.

## Read the code in this order

| Stage | Algorithm | What to look for |
| --- | --- | --- |
| 1. Capture and preprocess | Resize frames, convert from BGR to HSV, and blur a grayscale copy | Find these operations inside `Detector.process`. The gray copy is used for measuring changes between frames. |
| 2. Segment fire colors | HSV ranges with `inRange` | Read `fire_mask`. Red wraps around the hue scale, so the function combines two ranges. |
| 3. Find regions | Morphological opening and closing, then connected-component labeling | Read `find_regions`. Each connected group gets a bounding box and pixel area. |
| 4. Check fire over time | Absolute frame difference and bounding-box intersection over union (IoU) | An orange region must have enough changing pixels and overlap its previous location for several frames. |
| 5. Check smoke over time | MOG2 background subtraction, low saturation, persistence, and growth | Keep the phone still. MOG2 learns the background during the initial frames. A grayish foreground region must persist and grow before a warning appears. |
| 6. Display and alert | Bounding boxes and a console message when a warning starts | Run with both mask windows open to see which pixels become candidates and when they pass verification. |

## Practice and evaluate

Use the [dataset folders](datasets/README.md) to keep clips for threshold tuning separate from clips for final testing.

Run the same detector on a recorded clip without opening preview windows:

```powershell
python main.py --video "clip.mp4" --evaluate
```

The summary gives the number of frames, warning starts, and the first warning frame for each class. It estimates time from the clip's reported frame rate. If you know when the fire or smoke first appears, subtract that time from the first warning time to estimate detection delay. On a clip with neither, any warning is a false alarm.

1. Hold a bright orange object still, then move it. Compare the candidate mask and warning in both cases.
2. Replay recorded clips of fire and smoke from a fixed viewpoint. Include ordinary scenes with steam, moving people, and lighting changes.
3. Write down detections, missed events, false alarms, and how long the first warning takes. Adjust one threshold at a time on some clips, then check it on separate clips.
4. Compare the results with and without the frame checks. This shows what the checks contribute beyond color segmentation alone.

The preview in `main.py` shows the coverage of each detected region. Coverage is the region's mask pixel count divided by the processed frame's pixel count, multiplied by 100. Evaluation mode reports the largest detected region for each class over the clip. The capture script shows a recording preview and saves the footage and snapshots.

The smoke detector tracks corners across frames with optical flow. When features across the image shift together, it clears smoke tracks and pauses warnings. Once the camera steadies, it spends one second rebuilding the background model before accepting new smoke candidates.

The thresholds in [fire_smoke_detector.py](fire_smoke_detector.py) are starting values. At a processed width of 640 pixels, the minimum region areas are 30 pixels for fire and 60 for smoke. A smoke region must persist for one second and stay at least 25% larger in area and 10% wider or taller than when first seen for at least 0.35 seconds. Smoke already visible during the first second can be learned as part of the background. Fire persistence still uses a frame count.
