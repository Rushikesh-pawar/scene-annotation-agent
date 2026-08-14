"""Tool implementations the agent can call, plus their Anthropic tool schemas.

Design notes:
- State lives on a ToolHarness instance (one per batch run) instead of module
  globals, so tests/re-runs don't leak state between them.
- Tools raise ToolExecutionError for anything the agent should treat as a
  failed tool call. The agent loop (agent.py) catches this, retries once,
  and escalates to request_human_review if the retry also fails -- that
  retry/escalate policy lives in the harness's tool-execution wrapper, not
  here, so it applies uniformly to every tool.
- run_detector() is a real (if simple) CV pipeline over the generated PNG --
  see detector.py. It does not read the manifest's ground-truth objects.
"""

import json
import uuid
from pathlib import Path

from detector import detect_objects
from models import FrameRecord


class ToolExecutionError(Exception):
    """Raised by a tool call the agent should see as a failed tool_result."""


class ToolHarness:
    def __init__(self, manifest_path: str):
        manifest_path = Path(manifest_path)
        raw = json.loads(manifest_path.read_text())
        self.frames: dict[str, FrameRecord] = {
            f["frame_id"]: FrameRecord(**f) for f in raw["frames"]
        }
        self.base_dir = manifest_path.parent

        self._loaded: set[str] = set()
        # Pre-seed committed annotations for frames whose manifest entry marks
        # them as already annotated in a prior run -- this is what makes the
        # "duplicate annotation attempt" failure case deterministic instead of
        # depending on the agent happening to call propose_annotation twice.
        self.annotations: dict[str, dict] = {
            f.frame_id: {"class": "prior_run", "bbox": [0, 0, 0, 0], "confidence": 1.0}
            for f in self.frames.values()
            if f.injected_failure == "duplicate"
        }
        self.review_flags: dict[str, str] = {}
        self.batch_complete = False

    # ---- tools -----------------------------------------------------------

    def load_frame(self, frame_id: str) -> dict:
        record = self.frames.get(frame_id)
        if record is None:
            raise ToolExecutionError(f"unknown frame_id: {frame_id!r}")

        video_path = self.base_dir / record.video_path
        if not video_path.exists() or video_path.stat().st_size == 0:
            raise ToolExecutionError(
                f"frame {frame_id} is corrupted or missing on disk ({video_path})"
            )

        self._loaded.add(frame_id)
        return {
            "frame_id": record.frame_id,
            "video_path": str(video_path),
            "lidar_path": str(self.base_dir / record.lidar_path),
            "timestamp": record.timestamp,
            "width": record.width,
            "height": record.height,
            "lidar_point_count": record.lidar_point_count,
        }

    def run_detector(self, frame_id: str) -> dict:
        if frame_id not in self._loaded:
            raise ToolExecutionError(
                f"frame {frame_id} was never successfully loaded -- call load_frame first"
            )
        record = self.frames[frame_id]
        video_path = self.base_dir / record.video_path
        lidar_path = self.base_dir / record.lidar_path
        try:
            detections = detect_objects(video_path, lidar_path)
        except Exception as exc:  # genuinely corrupted image data reaching cv2
            raise ToolExecutionError(f"detector crashed on frame {frame_id}: {exc}") from exc

        return {
            "frame_id": frame_id,
            "detections": [d.to_dict() for d in detections],
        }

    def propose_annotation(self, frame_id: str, detection: dict) -> dict:
        if frame_id not in self._loaded:
            raise ToolExecutionError(f"unknown or unloaded frame_id: {frame_id!r}")
        if frame_id in self.annotations:
            raise ToolExecutionError(
                f"duplicate_annotation: frame {frame_id} was already annotated "
                f"in a prior run -- refusing to overwrite"
            )
        annotation_id = f"ann_{uuid.uuid4().hex[:8]}"
        self.annotations[frame_id] = detection
        return {"status": "committed", "frame_id": frame_id, "annotation_id": annotation_id}

    def request_human_review(self, frame_id: str, reason: str) -> dict:
        self.review_flags[frame_id] = reason
        return {"status": "flagged", "frame_id": frame_id, "reason": reason}

    def mark_batch_complete(self) -> dict:
        self.batch_complete = True
        annotated = {k: v for k, v in self.annotations.items() if k in self._loaded}
        return {
            "status": "complete",
            "frames_annotated": len(annotated),
            "frames_flagged": len(self.review_flags),
            "frames_total": len(self.frames),
        }

    def dispatch(self, name: str, tool_input: dict) -> dict:
        """Look up and call a tool by name. Raises ToolExecutionError or KeyError."""
        method = getattr(self, name, None)
        if method is None:
            raise ToolExecutionError(f"no such tool: {name}")
        return method(**tool_input)


# ---- Anthropic tool schemas (manual loop -- see shared/tool-use-concepts.md) --

TOOL_SCHEMAS = [
    {
        "name": "load_frame",
        "description": (
            "Load a frame's metadata and file paths (video/image + LiDAR point cloud). "
            "Call this first for every frame_id before running the detector. Raises an "
            "error if the frame is missing or corrupted on disk."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "frame_id": {"type": "string", "description": "e.g. 'frame_001'"},
            },
            "required": ["frame_id"],
        },
    },
    {
        "name": "run_detector",
        "description": (
            "Run the object detector on a previously loaded frame. Returns a list of "
            "detections, each with a class, bounding box, and confidence in [0, 1]. "
            "May return zero detections. Low confidence (below ~0.6) or ambiguous "
            "detections should be flagged for human review rather than committed."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "frame_id": {"type": "string"},
            },
            "required": ["frame_id"],
        },
    },
    {
        "name": "propose_annotation",
        "description": (
            "Commit a single detection as the final annotation for a frame. Only call "
            "this for detections you are confident in. Fails if the frame already has "
            "a committed annotation (duplicate) -- if that happens, escalate instead of "
            "retrying with different data."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "frame_id": {"type": "string"},
                "detection": {
                    "type": "object",
                    "description": "One detection object as returned by run_detector.",
                    "properties": {
                        "class": {"type": "string"},
                        "bbox": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 4,
                            "maxItems": 4,
                        },
                        "confidence": {"type": "number"},
                    },
                    "required": ["class", "bbox", "confidence"],
                },
            },
            "required": ["frame_id", "detection"],
        },
    },
    {
        "name": "request_human_review",
        "description": (
            "Flag a frame for human review instead of committing an annotation. Use "
            "this for low-confidence or ambiguous detections, corrupted frames that "
            "can't be recovered, duplicate-annotation conflicts, or any other case "
            "where you should not guess."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "frame_id": {"type": "string"},
                "reason": {
                    "type": "string",
                    "description": "Short, specific reason -- this is logged and shown to the human reviewer.",
                },
            },
            "required": ["frame_id", "reason"],
        },
    },
    {
        "name": "mark_batch_complete",
        "description": (
            "End the run. Call this only after every frame in the batch has either "
            "been annotated or flagged for review."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
]
