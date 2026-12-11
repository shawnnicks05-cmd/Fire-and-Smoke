from dataclasses import dataclass

import cv2
import numpy as np


# Thresholds are starting points for a fixed camera and 640-pixel-wide frames.
FRAME_WIDTH = 640
CHANGE_THRESHOLD = 20
FIRE_FRAMES = 4
SMOKE_PERSISTENCE_SECONDS = 1.0
SMOKE_GROWTH_SECONDS = 0.35
BACKGROUND_WARMUP_SECONDS = 1.0
MOTION_CHECK_INTERVAL = 0.12
MIN_CAMERA_SHIFT = 1.5
MIN_FIRE_AREA = 30
MIN_SMOKE_AREA = 60
FIRE_COLOR = (0, 80, 255)
SMOKE_COLOR = (255, 220, 0)
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


@dataclass
class Region:
    box: tuple[int, int, int, int]
    area: int
    frames: int
    first_area: int
    first_extent: tuple[int, int]
    first_seen: float
    growth_since: float | None = None


def fire_mask(hsv):
    # OpenCV hue wraps at red, so test both ends of the hue scale.
    warm = cv2.inRange(hsv, (0, 100, 150), (35, 255, 255))
    red = cv2.inRange(hsv, (170, 100, 150), (179, 255, 255))
    return cv2.bitwise_or(warm, red)


def smoke_mask(hsv, foreground):
    # Keep moving pixels with weak color and filter out very dark pixels.
    grayish = cv2.inRange(hsv, (0, 0, 70), (179, 65, 255))
    return cv2.bitwise_and(grayish, foreground)


def camera_has_shifted(previous_gray, gray):
    # Camera motion shifts features across the scene in a similar direction.
    points = cv2.goodFeaturesToTrack(previous_gray, 100, 0.01, 12)
    if points is None or len(points) < 8:
        return False

    next_points = np.empty_like(points)
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(previous_gray, gray, points, next_points)
    if tracked is None or status is None:
        return False

    valid = status.ravel() == 1
    origins = points.reshape(-1, 2)[valid]
    if len(origins) < 8:
        return False

    shifts = tracked.reshape(-1, 2)[valid] - origins
    shift = np.median(shifts, axis=0)
    if np.linalg.norm(shift) < MIN_CAMERA_SHIFT:
        return False

    consistent = np.linalg.norm(shifts - shift, axis=1) <= max(1.5, np.linalg.norm(shift) * 0.5)
    support = origins[consistent]
    if len(support) < max(8, len(origins) * 0.55):
        return False

    height, width = gray.shape
    return bool(np.ptp(support[:, 0]) >= width * 0.35
                or np.ptp(support[:, 1]) >= height * 0.35)


def overlap(first, second):
    """Calculate intersection over union for two bounding boxes."""
    x1, y1, w1, h1 = first
    x2, y2, w2, h2 = second
    width = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
    height = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
    intersection = width * height
    return intersection / (w1 * h1 + w2 * h2 - intersection)


def find_regions(mask, previous, min_area, timestamp, motion=None):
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
            growth_since = None
            if motion is None:
                old_width, old_height = match.first_extent
                # A brighter patch within the same footprint is insufficient.
                spreads = width >= old_width * 1.10 or height >= old_height * 1.10
                if area >= match.first_area * 1.25 and spreads:
                    growth_since = match.growth_since
                    if growth_since is None:
                        growth_since = timestamp
            regions.append(Region(box, area, match.frames + 1, match.first_area,
                                  match.first_extent, match.first_seen, growth_since))
            available.remove(match)
        else:
            regions.append(Region(box, area, 1, area, (width, height), timestamp))

    return clean, regions


def coverage_percent(area, frame):
    height, width = frame.shape[:2]
    return 100 * area / (height * width)


def draw_regions(frame, regions, label, color):
    for region in regions:
        x, y, width, height = region.box
        cv2.rectangle(frame, (x, y), (x + width - 1, y + height - 1), color, 2)
        caption = f"{label} {coverage_percent(region.area, frame):.3f}%"
        cv2.putText(frame, caption, (x, max(18, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


class Detector:
    def __init__(self):
        # MOG2 learns the background of a stationary camera.
        self.background = cv2.createBackgroundSubtractorMOG2(detectShadows=False)
        self.previous_gray = None
        self.fire_regions: list[Region] = []
        self.smoke_regions: list[Region] = []
        self.background_started: float | None = None
        self.last_timestamp: float | None = None
        self.motion_reference = None
        self.motion_checked_at = 0.0
        self.camera_moving = False

    def process(self, frame, timestamp):
        if self.background_started is None:
            self.background_started = timestamp
        if self.last_timestamp is not None and timestamp - self.last_timestamp > 0.5:
            self.smoke_regions.clear()
        self.last_timestamp = timestamp
        height = max(1, round(frame.shape[0] * FRAME_WIDTH / frame.shape[1]))
        frame = cv2.resize(frame, (FRAME_WIDTH, height))
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self.motion_reference is None:
            self.motion_reference = gray
            self.motion_checked_at = timestamp
        elif timestamp - self.motion_checked_at >= MOTION_CHECK_INTERVAL:
            moving = camera_has_shifted(self.motion_reference, gray)
            if self.camera_moving and not moving:
                self.background = cv2.createBackgroundSubtractorMOG2(detectShadows=False)
                self.background_started = timestamp
            self.camera_moving = moving
            self.motion_reference = gray
            self.motion_checked_at = timestamp

        # Fire candidates must change and persist in roughly the same location.
        changed = cv2.absdiff(gray, self.previous_gray) if self.previous_gray is not None else gray * 0
        _, motion = cv2.threshold(changed, CHANGE_THRESHOLD, 255, cv2.THRESH_BINARY)
        self.previous_gray = gray
        fire, self.fire_regions = find_regions(
            fire_mask(hsv), self.fire_regions, MIN_FIRE_AREA, timestamp, motion
        )
        confirmed_fire = [region for region in self.fire_regions if region.frames >= FIRE_FRAMES]

        # Give the background model time to learn before evaluating smoke.
        if self.camera_moving:
            self.smoke_regions.clear()
            return frame, fire, np.zeros_like(gray), confirmed_fire, []

        foreground = self.background.apply(frame)
        if timestamp - self.background_started < BACKGROUND_WARMUP_SECONDS:
            foreground.fill(0)
        smoke, self.smoke_regions = find_regions(
            smoke_mask(hsv, foreground), self.smoke_regions, MIN_SMOKE_AREA, timestamp
        )
        confirmed_smoke = [
            region for region in self.smoke_regions
            if timestamp - region.first_seen >= SMOKE_PERSISTENCE_SECONDS
            and region.growth_since is not None
            and timestamp - region.growth_since >= SMOKE_GROWTH_SECONDS
        ]

        return frame, fire, smoke, confirmed_fire, confirmed_smoke


