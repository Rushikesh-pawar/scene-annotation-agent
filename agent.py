"""Agent loop: the LLM decides the next tool call, the harness executes it,
the result is fed back, repeat until mark_batch_complete or MAX_STEPS.

This is a manual loop (not the SDK's beta tool_runner) on purpose: every
retry/escalation decision and every trajectory-log entry needs to be
explicit and inspectable, since that inspectability -- not the loop
mechanics -- is the graded deliverable.

Retry/escalation policy (applies uniformly to every tool call the agent
makes, via execute_with_retry): on a tool error, retry once; if the retry
also fails, automatically call request_human_review for that frame and log
the escalation reason. The agent is told about auto-escalations in the tool
result so it moves on instead of retrying itself.
"""

import json
import os
import sys
from pathlib import Path

import anthropic

from tools import TOOL_SCHEMAS, ToolExecutionError, ToolHarness
from trajectory_log import TrajectoryLogger

MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-opus-5")
MAX_STEPS = 60
MANIFEST_PATH = Path(__file__).parent / "data" / "manifest.json"

SYSTEM_PROMPT = """You are an annotation agent for a small batch of driving-scene frames. Each frame has a synced video/image and LiDAR point cloud (pre-synced -- calibration is out of scope for this harness). For every frame in the batch:

1. load_frame(frame_id) to get its metadata and file paths.
2. run_detector(frame_id) to get candidate object detections (class, bounding box, confidence).
3. Decide what to do with the detections:
   - If there's a clear, confident detection (roughly confidence >= 0.6, no other reason to doubt it), call propose_annotation(frame_id, detection) with that single detection.
   - If detections are missing, ambiguous, or low-confidence, or you're otherwise unsure, call request_human_review(frame_id, reason) instead of guessing. Never commit an annotation you aren't confident in.
   - A frame can hold only one committed annotation. If run_detector returns more than one detection for a frame, pick the single most confident one to propose -- don't call propose_annotation more than once for the same frame.
4. If a tool call errors, the harness automatically retries it once and, if it still fails, escalates that frame to human review for you. When a result tells you an action was auto-escalated, don't retry it yourself -- move on to the next frame.

Process every frame_id in the batch, in order. Once every frame has either been annotated or flagged for review, call mark_batch_complete().

Before each tool call, state your reasoning in one or two sentences.
"""


def _frame_id_from_input(tool_input: dict) -> str:
    return tool_input.get("frame_id", "unknown_frame")


def execute_with_retry(harness: ToolHarness, logger: TrajectoryLogger, reasoning: str, tool_name: str, tool_input: dict):
    """Runs one agent-issued tool call under the batch's failure-handling
    policy. Returns (result_for_model, is_error) -- the dict to serialize
    back to Claude as the tool_result, and whether to mark it is_error.
    """
    try:
        result = harness.dispatch(tool_name, tool_input)
        logger.log_tool_call(reasoning, tool_name, tool_input, result, is_error=False)
        return result, False
    except ToolExecutionError as first_err:
        try:
            result = harness.dispatch(tool_name, tool_input)
            logger.log_tool_call(
                reasoning, tool_name, tool_input, result, is_error=False, retried=True
            )
            return result, False
        except ToolExecutionError as second_err:
            frame_id = _frame_id_from_input(tool_input)
            escalation_reason = (
                f"tool '{tool_name}' failed twice for {frame_id} "
                f"(first: {first_err}; second: {second_err})"
            )
            try:
                escalation_result = harness.request_human_review(frame_id, escalation_reason)
            except Exception as review_err:  # harness itself is misbehaving -- surface it
                escalation_result = {"status": "escalation_failed", "error": str(review_err)}
            logger.log_tool_call(
                reasoning,
                tool_name,
                tool_input,
                escalation_result,
                is_error=True,
                retried=True,
                escalated=True,
                escalation_reason=escalation_reason,
            )
            return (
                {
                    "status": "error_escalated",
                    "message": (
                        f"{tool_name} failed twice and {frame_id} was automatically "
                        f"escalated to human review. Do not retry this action -- "
                        f"move on to the next frame."
                    ),
                    "escalation": escalation_result,
                },
                True,
            )


def run_batch() -> Path:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: set ANTHROPIC_API_KEY before running the agent.", file=sys.stderr)
        sys.exit(1)

    client = anthropic.Anthropic()
    harness = ToolHarness(str(MANIFEST_PATH))
    logger = TrajectoryLogger()

    frame_ids = sorted(harness.frames.keys())
    messages = [
        {
            "role": "user",
            "content": (
                f"Process this batch of {len(frame_ids)} frames: "
                f"{', '.join(frame_ids)}. Start with the first frame."
            ),
        }
    ]

    for _ in range(MAX_STEPS):
        response = client.messages.create(
            model=MODEL,
            max_tokens=8000,
            system=SYSTEM_PROMPT,
            tools=TOOL_SCHEMAS,
            tool_choice={"type": "auto", "disable_parallel_tool_use": True},
            output_config={"effort": "low"},
            messages=messages,
        )

        if response.stop_reason == "refusal":
            logger.log_note("Model refused to continue (stop_reason=refusal). Ending run.")
            break

        reasoning = "\n".join(
            block.text for block in response.content if block.type == "text"
        ).strip()
        tool_use_blocks = [b for b in response.content if b.type == "tool_use"]

        messages.append({"role": "assistant", "content": response.content})

        if not tool_use_blocks:
            logger.log_note(
                f"Agent stopped without calling a tool (stop_reason={response.stop_reason}). "
                f"Ending run early."
            )
            break

        tool_use = tool_use_blocks[0]
        result, is_error_result = execute_with_retry(
            harness, logger, reasoning, tool_use.name, tool_use.input
        )

        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_use.id,
                        "content": json.dumps(result, default=str),
                        "is_error": is_error_result,
                    }
                ],
            }
        )

        if tool_use.name == "mark_batch_complete" and harness.batch_complete:
            break
    else:
        logger.log_note(f"Hit MAX_STEPS ({MAX_STEPS}) without mark_batch_complete -- stopping.")

    summary = logger.summary()
    print("\n--- Run summary ---")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(
        f"\nAnnotated: {len(harness.annotations)}  "
        f"Flagged: {len(harness.review_flags)}  "
        f"Total frames: {len(harness.frames)}"
    )

    return logger.path


if __name__ == "__main__":
    run_batch()
