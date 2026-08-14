"""Shared data model for the annotation harness.

Kept intentionally small: a Frame, a Detection, and an Annotation. Everything
else (trajectory logging, eval) works off dicts derived from these.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class FrameRecord:
    """One row of the dataset manifest (data/manifest.json)."""

    frame_id: str
    video_path: str
    lidar_path: str
    timestamp: float
    width: int
    height: int
    lidar_point_count: int
    # Ground-truth fields below are NEVER returned by load_frame/run_detector —
    # they exist only so eval.py can score the agent's decisions afterwards.
    injected_failure: Optional[str] = None  # "corrupted" | "ambiguous" | "duplicate" | None
    true_objects: list = field(default_factory=list)  # [{"class": str, "bbox": [...]}]


@dataclass
class Detection:
    """One object hypothesis from run_detector."""

    cls: str
    bbox: list  # [x1, y1, x2, y2] in pixel coords
    confidence: float

    def to_dict(self) -> dict:
        return {"class": self.cls, "bbox": self.bbox, "confidence": round(self.confidence, 3)}


@dataclass
class Annotation:
    """A committed annotation, produced by propose_annotation."""

    frame_id: str
    detection: dict
    annotation_id: str


@dataclass
class ReviewFlag:
    """A frame flagged for human review instead of annotated."""

    frame_id: str
    reason: str
