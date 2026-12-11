# Evaluation videos

The detector uses hand-written rules. Use these clips to tune thresholds and measure how well those rules work.

- **tuning/** holds clips you watch while adjusting the detector.
- **test/** holds separate recordings you use after choosing the thresholds. Keep clips from the same recording in the same split.

Include clips of fire, smoke, and ordinary scenes. For ordinary scenes, try orange objects, steam, and lighting changes. Use a fixed viewpoint when recording smoke tests.

For each clip, record its expected result (fire, smoke, both, or neither), when fire or smoke first becomes visible, and the source of the footage.

From the project folder, run:

```powershell
python main.py --video "datasets/tuning/fire_01.mp4" --evaluate
```

Replace the example filename with a clip you have added. Keep the video files locally. Git ignores the clip folders while tracking their empty placeholders.

## Record clips from a phone camera

Pass the phone's live video URL to the capture script. The script saves the full scene as a local AVI clip so the detector can compare consecutive frames.

```powershell
python data_capture.py "http://192.168.254.103:4747/video" normal_01 --seconds 15
python main.py --video "datasets/tuning/normal_01.avi" --evaluate
```

Replace the URL with the one shown by your camera app. Press **Q** or **Esc** to stop early. Add `--rotate` if the picture is sideways or `--split test` to record a separate test clip. Keep the phone still and leave a few seconds of clear background at the start of smoke clips. The recorder targets 10 FPS, so timing can drift if the stream delivers frames more slowly.

## Videos on a remote server

If several recorded clips are served from the same IP, copy the example list and edit the copy.

```powershell
Copy-Item datasets/remote.example.json datasets/remote.json
python main.py --dataset smoke_01 --evaluate
```

Before running the second command, set `server` in `remote.json` to your server's HTTP or HTTPS address, including its port if needed. Under `videos`, give each clip a name and its file path on that server. Each resulting URL must open the video file directly. Git ignores `remote.json` so your server address stays local.

Use `--dataset-file` to choose a different list, for example `python main.py --dataset smoke_01 --dataset-file my-clips.json --evaluate`. Omit `--evaluate` to open the preview.
