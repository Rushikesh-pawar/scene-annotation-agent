"""A small rule-based detector -- NOT a trained model.

Pipeline: HSV color threshold -> contours -> bounding boxes, with confidence
built from three real (if crude) signals measured off the actual pixels/points:
  - color purity: how much of the bbox is the target color vs. noise
  - rectangularity: contour area / bbox area (clean rectangles score near 1;
    noisy/blurred blobs score lower)
  - lidar corroboration: fraction of expected point density inside the bbox

This is deliberately simple. It does not read the dataset's ground-truth
objects -- confidence on the "ambiguous" frame is genuinely earned by weak
signal (heavy image noise + low pixel saturation + sparse lidar), not
injected as a label.
"""

from pathlib import Path

import cv2
import numpy as np

from models import Detection

# HSV ranges and class names for the three synthetic object colors used by
# data/generate_dataset.py. (hue, sat_min, val_min) -> (hue_tolerance)
CLASS_COLOR_RANGES = {
    "car": {"hsv_low": (100, 80, 60), "hsv_high": (130, 255, 255)},       # blue
    "pedestrian": {"hsv_low": (40, 80, 60), "hsv_high": (80, 255, 255)},  # green
    "cyclist": {"hsv_low": (0, 100, 80), "hsv_high": (15, 255, 255)},     # red/orange
}

MIN_CONTOUR_AREA = 60  # px^2 -- filters out single-pixel noise specks
EXPECTED_LIDAR_DENSITY = 0.08  # points per bbox-pixel for a "fully corroborated" object


def _lidar_density_score(lidar_points: np.ndarray, bbox: list) -> float:
    if lidar_points.size == 0:
        return 0.0
    x1, y1, x2, y2 = bbox
    in_box = (
        (lidar_points[:, 0] >= x1)
        & (lidar_points[:, 0] <= x2)
        & (lidar_points[:, 1] >= y1)
        & (lidar_points[:, 1] <= y2)
    )
    count = int(in_box.sum())
    area = max((x2 - x1) * (y2 - y1), 1)
    density = count / area
    return float(min(density / EXPECTED_LIDAR_DENSITY, 1.0))


def detect_objects(image_path: Path, lidar_path: Path) -> list[Detection]:
    image = cv2.imread(str(image_path))
    if image is None or image.size == 0:
        raise ValueError(f"could not decode image at {image_path}")

    lidar_points = np.load(lidar_path) if Path(lidar_path).exists() else np.empty((0, 3))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    detections: list[Detection] = []
    for cls, ranges in CLASS_COLOR_RANGES.items():
        mask = cv2.inRange(hsv, np.array(ranges["hsv_low"]), np.array(ranges["hsv_high"]))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < MIN_CONTOUR_AREA:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            bbox = [float(x), float(y), float(x + w), float(y + h)]
            bbox_area = max(w * h, 1)

            rectangularity = min(area / bbox_area, 1.0)

            bbox_mask_pixels = mask[y : y + h, x : x + w]
            color_purity = float(np.count_nonzero(bbox_mask_pixels)) / bbox_area

            lidar_score = _lidar_density_score(lidar_points, bbox)

            confidence = 0.45 * color_purity + 0.35 * rectangularity + 0.20 * lidar_score
            confidence = max(0.0, min(confidence, 1.0))

            detections.append(Detection(cls=cls, bbox=bbox, confidence=confidence))

    return detections
