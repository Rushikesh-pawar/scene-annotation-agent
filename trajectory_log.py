"""Structured trajectory logging -- the main inspectability deliverable.

One JSON entry per action: every tool call, its arguments, its result, and
the agent's stated reasoning (the text Claude wrote immediately before the
tool call). Written incrementally to logs/trajectory_<run_id>.json and also
printed to stdout as the run proceeds.
"""

import json
import time
from pathlib import Path
from typing import Optional


class TrajectoryLogger:
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = time.strftime("%Y%m%d_%H%M%S")
        self.path = self.log_dir / f"trajectory_{self.run_id}.json"
        self.entries: list[dict] = []

    def _write(self) -> None:
        self.path.write_text(json.dumps(self.entries, indent=2))

    def _append(self, entry: dict) -> dict:
        entry["step"] = len(self.entries)
        entry["ts"] = time.time()
        self.entries.append(entry)
        self._write()
        self._print(entry)
        return entry

    def log_tool_call(
        self,
        reasoning: str,
        tool_name: str,
        tool_input: dict,
        result,
        is_error: bool,
        retried: bool = False,
        escalated: bool = False,
        escalation_reason: Optional[str] = None,
    ) -> dict:
        return self._append(
            {
                "type": "tool_call",
                "reasoning": reasoning,
                "tool_name": tool_name,
                "tool_input": tool_input,
                "result": result,
                "is_error": is_error,
                "retried": retried,
                "escalated": escalated,
                "escalation_reason": escalation_reason,
            }
        )

    def log_note(self, message: str) -> dict:
        return self._append({"type": "note", "message": message})

    def _print(self, entry: dict) -> None:
        if entry["type"] == "note":
            print(f"[{entry['step']:02d}] NOTE: {entry['message']}")
            return

        prefix = f"[{entry['step']:02d}]"
        if entry["reasoning"]:
            print(f"{prefix} reasoning: {entry['reasoning'].strip()[:200]}")
        flags = []
        if entry["retried"]:
            flags.append("retried")
        if entry["escalated"]:
            flags.append("ESCALATED")
        flag_str = f" ({', '.join(flags)})" if flags else ""
        status = "ERROR" if entry["is_error"] else "ok"
        print(
            f"{prefix} tool_call: {entry['tool_name']}({entry['tool_input']}) "
            f"-> [{status}]{flag_str} {entry['result']}"
        )

    def summary(self) -> dict:
        tool_calls = [e for e in self.entries if e["type"] == "tool_call"]
        return {
            "run_id": self.run_id,
            "log_path": str(self.path),
            "total_actions": len(tool_calls),
            "errors": sum(1 for e in tool_calls if e["is_error"]),
            "escalations": sum(1 for e in tool_calls if e["escalated"]),
        }
