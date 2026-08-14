# AI Usage

## AI tools and models used

- **Claude Code** (Anthropic's CLI coding agent) for implementation and
  testing of every file in this repo. The design itself -- tool interfaces,
  agent loop shape, failure-injection cases, retry/escalate policy, and
  eval metric definitions -- was mine; I specified it up front in a
  detailed prompt (see below) and directed the build from there. Claude
  Code wrote the code to that spec and ran the tests I asked for (plus a
  few of its own) rather than proposing the architecture itself.
- **Claude Opus 5** (`claude-opus-5`) is also the model the *deployed agent
  itself* calls at runtime (`agent.py`), configurable via the
  `ANTHROPIC_MODEL` env var. This is a separate use of the same model
  family: one is "AI helping build the tool," the other is "AI running
  inside the tool being submitted."

## What it was used for

Building to my specification: the synthetic dataset generator
(`data/generate_dataset.py`), the shared data model (`models.py`), the
rule-based CV detector (`detector.py`), the tool schemas and harness state
machine (`tools.py`), the trajectory logging schema (`trajectory_log.py`),
the agent loop with retry/escalate handling (`agent.py`), and the
ground-truth eval script (`eval.py`). I reviewed each piece as it was
built, directed two rounds of fixes after testing surfaced real bugs (see
below), and had it run the agent live against the Anthropic API so I could
verify the actual output rather than trusting the code by inspection alone.

## Representative prompts / instructions

- My original project brief (paraphrased) laid out the actual design, not
  just a goal: "Build an LLM agent that processes driving-scene frames and
  produces annotations, flagging low-confidence frames for human review.
  Tools: `load_frame`, `run_detector`, `propose_annotation`,
  `request_human_review`, `mark_batch_complete`. Requirements: agent loop
  with a tool harness, trajectory logging of every tool call/argument/
  result/reasoning, retry-once-then-escalate failure handling, 2-3 injected
  failure cases (corrupted frame, ambiguous detection, duplicate
  annotation), an eval script computing % correctly annotated / %
  correctly flagged / % silently wrong, and a README + AI_USAGE skeleton.
  Push back if I over-scope." The tool signatures, the failure taxonomy,
  the retry-then-escalate policy, and the three-way eval metric all came
  from this prompt -- Claude Code's job was turning that spec into working
  code, not inventing the approach.
- "this was my assignment [full take-home spec] -- continue" -- prompted
  filling the gaps between what I'd already built and the actual required
  deliverables (technical note, filled-in AI_USAGE, demo evidence).
- Direct instruction not to over-engineer: e.g. when the detector
  already existed and worked, I didn't rebuild it; when `propose_annotation`
  already enforced one-annotation-per-frame, I adapted the agent's prompt
  to that constraint rather than changing a working tool's contract.

## Which parts were substantially AI-generated

Effectively all of the source code's *text* was written by Claude Code, not
hand-typed by me first and corrected. But the plan it was written against
was mine: I specified the tool interfaces, the agent loop's shape, which
three failure modes to inject and why, the retry-once-then-escalate policy,
and the eval script's metric definitions before any code existed. Claude
Code's contribution was execution -- syntax, control flow, the CV detector
math, the trajectory-log schema details -- plus catching bugs during
testing (below). My role beyond planning was steering scope (e.g. rejecting
a real dataset in favor of synthetic data, per my own explicit tradeoff),
reviewing the actual diffs and tool-call trace as they happened, and
deciding when something needed a real test versus reading the code and
moving on.

## How I reviewed, tested, or modified the output

- Ran `python3 -m py_compile` across every module before trusting any of
  it imported cleanly, which caught a Python-version issue immediately
  (see below).
- Before spending API calls on a live run, drove `ToolHarness` and
  `execute_with_retry` directly with a scripted sequence covering a normal
  frame, the corrupted frame, the duplicate frame, and the ambiguous frame
  -- to verify the retry/escalation logic and trajectory logging were
  correct independent of the LLM's behavior.
- Ran the eval script against that scripted test log and caught a real bug
  in it (below) before trusting it against a live run.
- Ran the full agent end-to-end against the real Anthropic API on all 12
  frames, read the printed trajectory line-by-line, and cross-checked the
  final `eval.py` table against `data/manifest.json`'s ground truth by
  hand for a few frames.
- Checked the repo for leaked secrets before treating anything as final
  (see below) -- this caught a real issue.

## Important errors or limitations encountered

- **Python 3.9 incompatibility.** `trajectory_log.py` used `str | None`
  union-type syntax, which requires Python 3.10+. The only Python
  available in this environment is 3.9.6, so this crashed on import.
  Fixed by switching to `typing.Optional[str]`.
- **`eval.py` didn't recognize auto-escalations.** It only matched
  `request_human_review` tool calls by name to classify a frame as
  "flagged," but an auto-escalation (retry-then-escalate) is logged under
  the *original failing tool's* name with an `escalated` flag, not under
  `request_human_review`. This meant both injected failure cases that go
  through auto-escalation (`frame_008` corrupted, `frame_009` duplicate)
  were silently miscounted as "unprocessed" instead of "correctly
  flagged." Caught by testing `eval.py` against a scripted log before
  trusting it on a live run; fixed by checking the `escalated` flag first,
  independent of tool name.
- **A real API key ended up in a project file.** Claude Code's own local
  permission-approval file (`.claude/settings.local.json`) recorded the
  literal `export ANTHROPIC_API_KEY=...` command I approved, including the
  key value, as an allowed-command pattern. This was caught by a
  pre-submission secret scan (`grep -rl "sk-ant"`) and removed before
  packaging. Lesson: local tool-config directories need the same
  secret-scanning scrutiny as source files, and it's worth rotating any
  key that ever touched a chat transcript or local config file rather than
  assuming it's safe because it "wasn't committed."
