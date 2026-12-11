import argparse
import json
from pathlib import Path
from time import monotonic
from urllib.parse import quote, urlsplit

import cv2

from camera_config import PHONE_CAMERA_ROTATION, PHONE_CAMERA_URL

from fire_smoke_detector import (
    Detector,
    FIRE_COLOR,
    SMOKE_COLOR,
    coverage_percent,
    draw_regions,
)


def run(source, show_masks, evaluate=False, rotate_phone=False):
    camera = cv2.VideoCapture(source)
    try:
        if not camera.isOpened():
            raise SystemExit(f"Could not open {source!r}. Check DroidCam or the video path.")

        detector = Detector()
        active_alerts = set()
        first_alert: dict[str, int | None] = {"Possible fire": None, "Possible smoke": None}
        alert_count = dict.fromkeys(first_alert, 0)
        peak_coverage = dict.fromkeys(first_alert, 0.0)
        frame_number = 0
        fps = camera.get(cv2.CAP_PROP_FPS) if isinstance(source, str) else 0
        recorded = isinstance(source, str) and (evaluate or "://" not in source)
        delay = max(1, round(1000 / fps)) if fps > 0 else 1

        while True:
            success, frame = camera.read()
            if not success:
                if isinstance(source, int) or frame_number == 0:
                    raise SystemExit("Could not read a frame from the video source.")
                break

            frame_number += 1
            if rotate_phone:
                frame = cv2.rotate(frame, PHONE_CAMERA_ROTATION)
            timestamp = (frame_number - 1) / fps if recorded and fps > 0 else monotonic()
            frame, fire, smoke, confirmed_fire, confirmed_smoke = detector.process(frame, timestamp)

            # Count each transition into a warning once.
            alerts = set()
            if confirmed_fire:
                alerts.add("Possible fire")
            if confirmed_smoke:
                alerts.add("Possible smoke")
            for warning in sorted(alerts - active_alerts):
                if evaluate:
                    alert_count[warning] += 1
                    if first_alert[warning] is None:
                        first_alert[warning] = frame_number
                else:
                    print(warning, flush=True)
            active_alerts = alerts

            if evaluate:
                for warning, regions in (("Possible fire", confirmed_fire),
                                         ("Possible smoke", confirmed_smoke)):
                    for region in regions:
                        peak = coverage_percent(region.area, frame)
                        peak_coverage[warning] = max(peak_coverage[warning], peak)
                continue

            draw_regions(frame, confirmed_fire, "Possible fire", FIRE_COLOR)
            draw_regions(frame, confirmed_smoke, "Possible smoke", SMOKE_COLOR)
            cv2.imshow("Camera preview", frame)
            if show_masks:
                cv2.imshow("Fire candidates", fire)
                cv2.imshow("Smoke candidates", smoke)
            if cv2.waitKey(delay) & 0xFF == ord("q"):
                break

        if evaluate:
            print(f"Frames processed: {frame_number}")
            for warning, first_frame in first_alert.items():
                first = "none" if first_frame is None else f"frame {first_frame}"
                if first_frame is not None and fps > 0:
                    first += f" (~{(first_frame - 1) / fps:.2f} s into video)"
                print(f"{warning}: {alert_count[warning]} warning starts, first at {first}")
                print(f"  Largest detected region: {peak_coverage[warning]:.3f}% of frame")
    finally:
        camera.release()
        if not evaluate:
            cv2.destroyAllWindows()


def dataset_url(config_path, name):
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    server = config["server"].rstrip("/")
    address = urlsplit(server)
    if address.scheme not in ("http", "https") or not address.hostname:
        raise ValueError("Dataset server must be an HTTP or HTTPS address.")
    if address.query or address.fragment:
        raise ValueError("Dataset server address must end at the base path.")

    videos = config["videos"]
    if name not in videos:
        raise ValueError(f"Unknown dataset clip {name!r}. Available: {', '.join(videos)}")
    path = videos[name].lstrip("/")
    if not path:
        raise ValueError(f"Dataset clip {name!r} needs a video path.")
    return f"{server}/{quote(path)}"


def main():
    parser = argparse.ArgumentParser(description="Detect possible fire and smoke in video.")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--camera", type=int, help="Use a Windows camera index instead of the phone stream")
    sources.add_argument("--video", help="Local path or URL of a recorded video")
    sources.add_argument("--dataset", help="Clip name from a remote dataset file")
    parser.add_argument("--dataset-file", type=Path,
                        default=Path(__file__).with_name("datasets") / "remote.json",
                        help="JSON file listing the server and clip paths")
    parser.add_argument("--hide-masks", action="store_true", help="Show only the annotated preview")
    parser.add_argument("--evaluate", action="store_true", help="Summarize a recorded clip without opening windows")
    args = parser.parse_args()
    if args.evaluate and args.video is None and args.dataset is None:
        parser.error("--evaluate requires --video or --dataset")

    source = PHONE_CAMERA_URL
    if args.dataset is not None:
        try:
            source = dataset_url(args.dataset_file, args.dataset)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            parser.error(f"Could not read {args.dataset_file}: {error}")
    elif args.video is not None:
        source = args.video
    elif args.camera is not None:
        source = args.camera
    run(source, not args.hide_masks, args.evaluate, rotate_phone=source == PHONE_CAMERA_URL)


if __name__ == "__main__":
    main()
