"""Evaluation script -- scores the agent's committed annotations and review
flags against the synthetic dataset's own ground truth (data/manifest.json's
per-frame true_objects / injected_failure fields).

Ground truth here is the dataset generator's labels, not hand-labeled --
this is a synthetic batch with programmatically known objects, so there's
no independent human label to check against yet. That's a stated scoping
tradeoff (see README): faster than hand-labeling ~12 frames, at the cost of
not catching a case where the *ground truth itself* is debatable. To swap
in your own hand labels, edit data/manifest.json's true_objects /
injected_failure fields directly -- eval.py reads them from there.

Metric definitions:
  correctly_annotated    -- frame had no injected failure, was annotated
                             (not flagged), and the committed class matches
                             one of the frame's true objects.
  correctly_flagged      -- frame had an injected failure (corrupted /
                             ambiguous / duplicate) and was flagged for
                             review (manually or via auto-escalation).
  silently_wrong         -- frame was annotated when it should have been
                             flagged, or annotated with the wrong class.
                             This is the dangerous case the harness exists
                             to prevent.
  unnecessarily_flagged  -- frame had no injected failure but was flagged
                             anyway (overly cautious, not dangerous).
  unprocessed            -- the agent never reached this frame.
"""

import json
import sys
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"
LOGS_DIR = Path(__file__).parent / "logs"


def latest_log_path() -> Path:
    logs = sorted(LOGS_DIR.glob("trajectory_*.json"))
    if not logs:
        raise SystemExit("No trajectory logs found in logs/ -- run `python agent.py` first.")
    return logs[-1]


def reconstruct_outcomes(log_path: Path) -> dict:
    """Replays the trajectory log to find each frame's final outcome:
    annotated (with its committed class) or flagged (with its reason).
    Frames absent from the result were never reached by the agent.

    An auto-escalation (agent.py's execute_with_retry calling
    request_human_review after a tool fails twice) is logged under the
    *original* failing tool's name with escalated=True -- not under
    "request_human_review" -- so it's checked for before the per-tool-name
    dispatch below, not as one of its branches.
    """
    entries = json.loads(log_path.read_text())
    outcomes: dict[str, dict] = {}
    for entry in entries:
        if entry.get("type") != "tool_call":
            continue
        tool_input = entry["tool_input"]
        frame_id = tool_input.get("frame_id")
        if not frame_id:
            continue

        if entry.get("escalated"):
            outcomes[frame_id] = {"action": "flagged", "reason": entry.get("escalation_reason")}
            continue
        if entry.get("is_error"):
            continue

        name = entry["tool_name"]
        if name == "propose_annotation":
            outcomes[frame_id] = {
                "action": "annotated",
                "class": tool_input["detection"].get("class"),
            }
        elif name == "request_human_review":
            outcomes[frame_id] = {"action": "flagged", "reason": tool_input.get("reason")}
    return outcomes


def evaluate(manifest: dict, outcomes: dict) -> list[dict]:
    rows = []
    for frame in manifest["frames"]:
        frame_id = frame["frame_id"]
        true_classes = {obj["class"] for obj in frame["true_objects"]}
        expected_action = "flag" if frame["injected_failure"] else "annotate"
        outcome = outcomes.get(frame_id)

        if outcome is None:
            verdict = "unprocessed"
        elif outcome["action"] == "flagged":
            verdict = "correctly_flagged" if expected_action == "flag" else "unnecessarily_flagged"
        elif expected_action == "flag":
            verdict = "silently_wrong"
        elif outcome["class"] in true_classes:
            verdict = "correctly_annotated"
        else:
            verdict = "silently_wrong"

        rows.append(
            {
                "frame_id": frame_id,
                "injected_failure": frame["injected_failure"],
                "true_classes": sorted(true_classes) or ["(none)"],
                "expected_action": expected_action,
                "actual_action": outcome["action"] if outcome else "none",
                "annotated_class": outcome.get("class") if outcome else None,
                "verdict": verdict,
            }
        )
    return rows


def print_report(rows: list[dict]) -> None:
    header = f"{'frame':<12}{'expected':<10}{'actual':<10}{'class':<14}{'verdict':<22}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['frame_id']:<12}{r['expected_action']:<10}{r['actual_action']:<10}"
            f"{str(r['annotated_class']):<14}{r['verdict']:<22}"
        )

    total = len(rows)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1

    print("\n--- Summary ---")
    for key in (
        "correctly_annotated",
        "correctly_flagged",
        "silently_wrong",
        "unnecessarily_flagged",
        "unprocessed",
    ):
        n = counts.get(key, 0)
        print(f"{key:<24} {n:>2} / {total}  ({100 * n / total:.0f}%)")


def main() -> None:
    log_path = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_log_path()
    manifest = json.loads(MANIFEST_PATH.read_text())
    outcomes = reconstruct_outcomes(log_path)
    rows = evaluate(manifest, outcomes)
    print(f"Evaluating {log_path.name} against {MANIFEST_PATH}\n")
    print_report(rows)


if __name__ == "__main__":
    main()
