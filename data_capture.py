import argparse
from pathlib import Path
from time import monotonic

import cv2

from camera_config import PHONE_CAMERA_ROTATION, PHONE_CAMERA_URL


def record(url, output, seconds, rotate, category):
    if output.exists():
        raise SystemExit(f"{output} already exists. Choose another clip name.")

    camera = cv2.VideoCapture(url)
    writer = None
    frames_written = 0
    images_saved = 0
    image_folder = output.parent / "images" / category
    fps = 10
    try:
        if not camera.isOpened():
            raise SystemExit("Could not connect. Check the camera URL and Wi-Fi connection.")
        window = "Dataset capture"
        cv2.namedWindow(window)
        start = None

        def on_click(event, x, y, flags, param):
            nonlocal start
            if event == cv2.EVENT_LBUTTONDOWN and 10 <= x <= 180 and 10 <= y <= 45:
                if start is None:
                    start = monotonic()

        cv2.setMouseCallback(window, on_click)
        while start is None or monotonic() - start < seconds:
            success, frame = camera.read()
            if not success:
                raise SystemExit("Could not read a frame from the camera.")

            frame = cv2.rotate(frame, PHONE_CAMERA_ROTATION)
            if rotate:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

            preview = frame.copy()
            if start is None:
                cv2.rectangle(preview, (10, 10), (180, 45), (0, 120, 0), -1)
                cv2.putText(preview, "Start Recording", (18, 33),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            else:
                cv2.putText(preview, "Recording", (18, 33),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

            cv2.imshow(window, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

            if start is None:
                continue

            if writer is None:
                height, width = frame.shape[:2]
                codec = cv2.VideoWriter.fourcc("M", "J", "P", "G")
                writer = cv2.VideoWriter(str(output), codec, fps, (width, height))
                if not writer.isOpened():
                    raise SystemExit(f"Could not create {output}.")

            if monotonic() - start >= frames_written / fps:
                writer.write(frame)
                frames_written += 1

                # Save one clean image for every second of recorded video.
                if frames_written % fps == 0:
                    image_folder.mkdir(parents=True, exist_ok=True)
                    image_path = image_folder / f"{output.stem}_{frames_written:04d}.jpg"
                    if cv2.imwrite(str(image_path), frame):
                        images_saved += 1
                    else:
                        print(f"Could not save {image_path}")
    finally:
        camera.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
 
    if frames_written:
        print(f"Saved {frames_written} frames to {output}")
        print(f"Saved {images_saved} dataset images.")
    else:
        print("No recording saved.")


def main():
    parser = argparse.ArgumentParser(description="Record a dataset clip from a phone camera.")
    parser.add_argument("name", nargs="?", help="Clip name, for example smoke_01")
    parser.add_argument("--split", choices=("tuning", "test"), default="tuning")
    parser.add_argument("--seconds", type=int, default=15)
    parser.add_argument("--rotate", action="store_true", help="Rotate the video clockwise")
    args = parser.parse_args()
    clip_name = args.name or input("Enter clip name: ").strip()
    if not clip_name or not all(char.isalnum() or char in "_-" for char in clip_name):
        parser.error("Use letters, numbers, underscores or hyphens for the clip name.")

    category = input("What are you recording? (fire/smoke/normal): ").strip().lower()
    if category not in {"fire", "smoke", "normal"}:
        parser.error("Enter fire, smoke, or normal.")

    folder = Path(__file__).with_name("datasets") / args.split
    folder.mkdir(parents=True, exist_ok=True)
    record(PHONE_CAMERA_URL, folder / f"{clip_name}.avi", args.seconds, args.rotate, category)
    
if __name__ == "__main__":
    main()
