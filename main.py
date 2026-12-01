import argparse
from dataclasses import dataclass

import cv2


# Thresholds are starting points for a fixed camera and 640-pixel-wide frames.
FRAME_WIDTH = 640
CHANGE_THRESHOLD = 20
FIRE_FRAMES = 4
SMOKE_FRAMES = 8
BACKGROUND_WARMUP = 30
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


@dataclass
class Region:
    box: tuple[int, int, int, int]
    area: int
    first_area: int
    frames: int


def fire_mask(hsv):
    # OpenCV hue wraps at red, so test both ends of the hue scale.
    warm = cv2.inRange(hsv, (0, 100, 150), (35, 255, 255))
    red = cv2.inRange(hsv, (170, 100, 150), (179, 255, 255))
    return cv2.bitwise_or(warm, red)


def smoke_mask(hsv, foreground):
    # Keep moving pixels with weak color and filter out very dark pixels.
    grayish = cv2.inRange(hsv, (0, 0, 70), (179, 65, 255))
    return cv2.bitwise_and(grayish, foreground)


def overlap(first, second):
    """Calculate intersection over union for two bounding boxes."""
    x1, y1, w1, h1 = first
    x2, y2, w2, h2 = second
    width = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
    height = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
    intersection = width * height
    return intersection / (w1 * h1 + w2 * h2 - intersection)


def find_regions(mask, previous, min_area, motion=None):
    # Opening removes specks. Closing fills small gaps.
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, KERNEL)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
    regions = []
    available = previous.copy()

    for label in range(1, count):
        x, y, width, height, area = map(int, stats[label])
        if area < min_area or area > mask.size * 0.5:
            continue

        if motion is not None:
            pixels = labels[y:y + height, x:x + width] == label
            changed = motion[y:y + height, x:x + width] > 0
            if (pixels & changed).sum() < area * 0.04:
                continue

        box = (x, y, width, height)
        match = max(available, key=lambda region: overlap(box, region.box), default=None)
        if match is not None and overlap(box, match.box) >= 0.25:
            regions.append(Region(box, area, match.first_area, match.frames + 1))
            available.remove(match)
        else:
            regions.append(Region(box, area, area, 1))

    return clean, regions


def draw_regions(frame, regions, label, color):
    for region in regions:
        x, y, width, height = region.box
        cv2.rectangle(frame, (x, y), (x + width - 1, y + height - 1), color, 2)
        cv2.putText(frame, label, (x, max(18, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def run(source, show_masks):
    camera = cv2.VideoCapture(source)
    try:
        if not camera.isOpened():
            raise SystemExit(f"Could not open {source!r}. Check DroidCam or the video path.")

        # MOG2 learns the background of a stationary camera.
        background = cv2.createBackgroundSubtractorMOG2(detectShadows=False)
        previous_gray = None
        fire_regions = []
        smoke_regions = []
        active_alerts = set()
        frame_number = 0
        delay = 1
        if isinstance(source, str):
            fps = camera.get(cv2.CAP_PROP_FPS)
            if fps > 0:
                delay = max(1, round(1000 / fps))

        while True:
            success, frame = camera.read()
            if not success:
                if isinstance(source, int) or frame_number == 0:
                    raise SystemExit("Could not read a frame from the video source.")
                break

            frame_number += 1
            height = max(1, round(frame.shape[0] * FRAME_WIDTH / frame.shape[1]))
            frame = cv2.resize(frame, (FRAME_WIDTH, height))
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)

            # Fire candidates must change and persist in roughly the same location.
            changed = cv2.absdiff(gray, previous_gray) if previous_gray is not None else gray * 0
            _, motion = cv2.threshold(changed, CHANGE_THRESHOLD, 255, cv2.THRESH_BINARY)
            previous_gray = gray
            fire, fire_regions = find_regions(fire_mask(hsv), fire_regions, 100, motion)
            confirmed_fire = [region for region in fire_regions if region.frames >= FIRE_FRAMES]

            # Give the background model time to learn before evaluating smoke.
            foreground = background.apply(frame)
            if frame_number <= BACKGROUND_WARMUP:
                foreground.fill(0)
            smoke, smoke_regions = find_regions(smoke_mask(hsv, foreground), smoke_regions, 180)
            confirmed_smoke = [
                region for region in smoke_regions
                if region.frames >= SMOKE_FRAMES and region.area >= 1.25 * region.first_area
            ]

            draw_regions(frame, confirmed_fire, "Possible fire", (0, 80, 255))
            draw_regions(frame, confirmed_smoke, "Possible smoke", (255, 220, 0))

            # Print once when each warning starts. The box stays visible while active.
            alerts = set()
            if confirmed_fire:
                alerts.add("Possible fire")
            if confirmed_smoke:
                alerts.add("Possible smoke")
            for warning in sorted(alerts - active_alerts):
                print(warning, flush=True)
            active_alerts = alerts

            cv2.imshow("Camera preview", frame)
            if show_masks:
                cv2.imshow("Fire candidates", fire)
                cv2.imshow("Smoke candidates", smoke)
            if cv2.waitKey(delay) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Detect possible fire and smoke in video.")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--camera", type=int, default=1, help="Camera index (default: 1)")
    sources.add_argument("--video", help="Path to a recorded video")
    parser.add_argument("--hide-masks", action="store_true", help="Show only the annotated preview")
    args = parser.parse_args()
    run(args.video if args.video is not None else args.camera, not args.hide_masks)


if __name__ == "__main__":
    main()
