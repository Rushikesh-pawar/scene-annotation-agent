"""Generates a small synthetic batch of driving-scene frames + LiDAR point
clouds, including 3 deliberately injected failure cases:

  frame_007 -- ambiguous/low-confidence: faint object + heavy image noise +
               sparse lidar corroboration. The detector should genuinely
               return low confidence here (not injected as a label).
  frame_008 -- corrupted/blank: the "video" file on disk is empty. load_frame
               should fail.
  frame_009 -- duplicate: a normal, clear frame, but ToolHarness pre-seeds a
               committed annotation for it (simulating a prior run), so the
               agent's propose_annotation call deterministically raises
               duplicate_annotation.

Run: python data/generate_dataset.py
Output: data/frames/*.png, data/lidar/*.npy, data/manifest.json
"""

import json
from pathlib import Path

import cv2
import numpy as np

DATA_DIR = Path(__file__).parent
FRAMES_DIR = DATA_DIR / "frames"
LIDAR_DIR = DATA_DIR / "lidar"
MANIFEST_PATH = DATA_DIR / "manifest.json"

WIDTH, HEIGHT = 480, 320
ROAD_GRAY = (70, 70, 70)

CLASS_BGR = {
    "car": (200, 90, 30),         # blue-ish (BGR)
    "pedestrian": (40, 160, 60),  # green
    "cyclist": (30, 60, 210),     # red/orange
}

RNG = np.random.default_rng(42)


def _blank_canvas() -> np.ndarray:
    img = np.full((HEIGHT, WIDTH, 3), ROAD_GRAY, dtype=np.uint8)
    cv2.rectangle(img, (0, HEIGHT - 40), (WIDTH, HEIGHT), (50, 50, 50), -1)  # road strip
    return img


def _draw_object(img: np.ndarray, cls: str, bbox: list, faint: bool = False) -> None:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    color = CLASS_BGR[cls]
    if faint:
        # Blend the object color weakly into the background instead of a
        # solid fill -- this is what makes the detector's color-purity and
        # rectangularity signals genuinely weak, not just noisy.
        roi = img[y1:y2, x1:x2]
        blended = (0.35 * np.array(color) + 0.65 * roi).astype(np.uint8)
        img[y1:y2, x1:x2] = blended
    else:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)


def _add_sensor_noise(img: np.ndarray, sigma: float) -> np.ndarray:
    noise = RNG.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _make_lidar(objects: list, sparse: bool = False) -> np.ndarray:
    """objects: list of (bbox) this frame's true objects are placed at."""
    points = []
    # sparse background noise across the whole frame
    n_bg = 60
    bg_x = RNG.uniform(0, WIDTH, n_bg)
    bg_y = RNG.uniform(0, HEIGHT, n_bg)
    bg_d = RNG.uniform(5, 40, n_bg)
    points.append(np.stack([bg_x, bg_y, bg_d], axis=1))

    for bbox in objects:
        x1, y1, x2, y2 = bbox
        n = 6 if sparse else RNG.integers(35, 70)
        px = RNG.uniform(x1, x2, n)
        py = RNG.uniform(y1, y2, n)
        pd = RNG.uniform(3, 25, n)
        points.append(np.stack([px, py, pd], axis=1))

    return np.concatenate(points, axis=0).astype(np.float32)


def _save_frame(frame_id: str, img: np.ndarray, lidar: np.ndarray) -> tuple[str, str, int]:
    frame_path = FRAMES_DIR / f"{frame_id}.png"
    lidar_path = LIDAR_DIR / f"{frame_id}.npy"
    cv2.imwrite(str(frame_path), img)
    np.save(lidar_path, lidar)
    return (
        str(frame_path.relative_to(DATA_DIR)),
        str(lidar_path.relative_to(DATA_DIR)),
        lidar.shape[0],
    )


def build_manifest() -> dict:
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    LIDAR_DIR.mkdir(parents=True, exist_ok=True)

    frames = []
    t = 1000.0

    def add_normal_frame(frame_id: str, objects: list):
        nonlocal t
        img = _blank_canvas()
        img = _add_sensor_noise(img, sigma=4)
        for cls, bbox in objects:
            _draw_object(img, cls, bbox)
        lidar = _make_lidar([bbox for _, bbox in objects])
        video_rel, lidar_rel, n_points = _save_frame(frame_id, img, lidar)
        frames.append(
            {
                "frame_id": frame_id,
                "video_path": video_rel,
                "lidar_path": lidar_rel,
                "timestamp": t,
                "width": WIDTH,
                "height": HEIGHT,
                "lidar_point_count": n_points,
                "injected_failure": None,
                "true_objects": [{"class": cls, "bbox": bbox} for cls, bbox in objects],
            }
        )
        t += 0.5

    # frames 001-006: clear, varied object counts/classes
    add_normal_frame("frame_001", [("car", [120, 140, 220, 200])])
    add_normal_frame("frame_002", [("pedestrian", [300, 160, 330, 230])])
    add_normal_frame(
        "frame_003", [("car", [60, 150, 160, 210]), ("cyclist", [260, 170, 300, 220])]
    )
    add_normal_frame("frame_004", [("cyclist", [200, 165, 235, 215])])
    add_normal_frame(
        "frame_005",
        [("car", [30, 145, 130, 205]), ("pedestrian", [370, 150, 400, 225])],
    )
    add_normal_frame("frame_006", [("car", [150, 140, 260, 205])])

    # frame_007: ambiguous / low-confidence -- faint object, heavy noise, sparse lidar
    t_bbox = [210, 160, 250, 210]
    img = _blank_canvas()
    _draw_object(img, "pedestrian", t_bbox, faint=True)
    img = _add_sensor_noise(img, sigma=28)
    lidar = _make_lidar([t_bbox], sparse=True)
    video_rel, lidar_rel, n_points = _save_frame("frame_007", img, lidar)
    frames.append(
        {
            "frame_id": "frame_007",
            "video_path": video_rel,
            "lidar_path": lidar_rel,
            "timestamp": t,
            "width": WIDTH,
            "height": HEIGHT,
            "lidar_point_count": n_points,
            "injected_failure": "ambiguous",
            "true_objects": [{"class": "pedestrian", "bbox": t_bbox}],
        }
    )
    t += 0.5

    # frame_008: corrupted/blank -- empty file on disk
    frame_path = FRAMES_DIR / "frame_008.png"
    lidar_path = LIDAR_DIR / "frame_008.npy"
    frame_path.write_bytes(b"")  # zero-byte file -> load_frame must reject this
    np.save(lidar_path, np.empty((0, 3), dtype=np.float32))
    frames.append(
        {
            "frame_id": "frame_008",
            "video_path": str(frame_path.relative_to(DATA_DIR)),
            "lidar_path": str(lidar_path.relative_to(DATA_DIR)),
            "timestamp": t,
            "width": WIDTH,
            "height": HEIGHT,
            "lidar_point_count": 0,
            "injected_failure": "corrupted",
            "true_objects": [],
        }
    )
    t += 0.5

    # frame_009: duplicate -- clear normal frame; ToolHarness pre-seeds a
    # committed annotation for any frame with injected_failure == "duplicate"
    dup_bbox = [140, 150, 230, 210]
    img = _blank_canvas()
    img = _add_sensor_noise(img, sigma=4)
    _draw_object(img, "car", dup_bbox)
    lidar = _make_lidar([dup_bbox])
    video_rel, lidar_rel, n_points = _save_frame("frame_009", img, lidar)
    frames.append(
        {
            "frame_id": "frame_009",
            "video_path": video_rel,
            "lidar_path": lidar_rel,
            "timestamp": t,
            "width": WIDTH,
            "height": HEIGHT,
            "lidar_point_count": n_points,
            "injected_failure": "duplicate",
            "true_objects": [{"class": "car", "bbox": dup_bbox}],
        }
    )
    t += 0.5

    # frames 010-012: more clear frames
    add_normal_frame("frame_010", [("pedestrian", [100, 155, 130, 225])])
    add_normal_frame(
        "frame_011", [("car", [250, 145, 360, 205]), ("cyclist", [60, 170, 95, 220])]
    )
    add_normal_frame("frame_012", [("car", [180, 150, 280, 210])])

    manifest = {"frames": frames}
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    manifest = build_manifest()
    print(f"Generated {len(manifest['frames'])} frames -> {MANIFEST_PATH}")
    for f in manifest["frames"]:
        tag = f" [{f['injected_failure']}]" if f["injected_failure"] else ""
        print(f"  {f['frame_id']}{tag}: {len(f['true_objects'])} true object(s)")
