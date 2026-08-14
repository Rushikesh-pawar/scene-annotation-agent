# Technical Note

**Problem Statement 1 — Build an Agent Harness**

## Why this problem, and why this task

I picked the agent harness track because the interesting part of an agent
system isn't "can the model call a tool" -- current models do that fine --
it's whether you can *trust* what it did without re-doing the work yourself.
That's a question about the harness, not the model: how failures are
surfaced, whether every decision is attributable, and whether the system
knows the difference between "confident" and "guessing."

I chose frame annotation for a driving scene specifically because it's a
domain where guessing has a real cost (a silently wrong bounding box on a
pedestrian is worse than an honest "I don't know"), and because it's easy to
build a small, controllable dataset where I know the right answer for every
frame, including a few I've deliberately broken. That last part mattered
more to me than the domain itself -- I wanted an evaluation I could actually
trust, not just a plausible demo.

## Key decisions and tradeoffs

**Synthetic data over a real public dataset.** Sourcing and pre-processing a
real driving dataset (KITTI, nuScenes) would have eaten a third of the time
budget on I/O and licensing rather than agent design. Instead,
`data/generate_dataset.py` builds 12 frames + LiDAR point clouds with known
ground truth baked in, plus 3 deliberately injected failures (a genuinely
low-signal ambiguous frame, a corrupted zero-byte file, and a duplicate
committed annotation). The cost: it's not real imagery, so detector accuracy
numbers don't transfer to anything. I judged that acceptable because the
detector was never the point -- the harness's response to detector output
is.

**A real, rule-based detector instead of a fixed script or a trained
model.** `detector.py` runs actual HSV color thresholding, contour
extraction, and a three-signal confidence score (color purity, shape
regularity, LiDAR point density in the box) over the generated pixels and
points. It doesn't read the dataset's ground truth. That means the
ambiguous frame's low confidence is *earned* by genuinely weak signal, not
injected as a label -- which is what makes the eval trustworthy rather than
circular.

**One committed annotation per frame.** `propose_annotation` refuses a
second call for a frame that already has one. This is a real limitation --
frames with two visible objects only get one annotated -- but it's also
what makes the "duplicate annotation" failure case a property of the system
in general, not a special-cased trick for one frame. I told the agent, via
the system prompt, to pick its single most confident detection on
multi-object frames rather than changing the tool's contract mid-project.

**Retry-once-then-auto-escalate, applied uniformly.** Every tool call goes
through one wrapper (`execute_with_retry` in `agent.py`): on error, retry
once; if that also fails, call `request_human_review` automatically and log
why. This means the agent doesn't need bespoke error-handling logic per
tool, and the trajectory log always shows *why* a frame ended up flagged,
even when the agent itself never explicitly asked for review.

**Effort setting.** The agent runs Claude Opus 5 at `effort: "low"` by
default. This is a mechanical, low-ambiguity task per step (load, detect,
decide, commit or flag) -- low effort was fast and, in testing, made
identical decisions to higher effort settings on every frame.

## What worked, what didn't

A full run against the live API annotated 9/12 frames correctly, flagged
all 3 injected-failure frames for the right reasons, and committed zero
silently-wrong annotations. Multi-object frames were handled as intended
(the agent picked its higher-confidence detection each time). The two
auto-escalation paths (corrupted file, duplicate annotation) fired exactly
where expected, and the genuinely ambiguous frame was flagged on its actual
merits (0.39 confidence, sparse LiDAR) rather than a hardcoded threshold on
a label.

What didn't fully work: 12 frames from one run is enough to demonstrate the
mechanism but not enough to say anything statistically meaningful about
reliability. I also caught a real bug during testing -- `eval.py` initially
failed to recognize auto-escalations as "flagged," because it only checked
for explicit `request_human_review` calls by tool name, and an
auto-escalation is logged under the *original* failing tool's name. I found
this by driving the harness through the corrupted and duplicate cases
directly, bypassing the LLM, before trusting numbers from a live run -- the
eval script needs its own tests, not just the agent.

## How I evaluated it

`eval.py` replays the trajectory log to reconstruct each frame's final
outcome (annotated with a class, or flagged with a reason) and compares it
against the dataset's known ground truth, producing five buckets:
correctly annotated, correctly flagged, silently wrong, unnecessarily
flagged, and unprocessed. `silently_wrong` is the metric that matters most
for a system like this -- it's the one that would let a bad label ship
without anyone noticing.

## What I'd build or test next

Scale to real imagery (even a small hand-picked slice of a public driving
dataset) to see whether the detector's confidence signal still
discriminates on real noise. Loosen the one-annotation-per-frame constraint
so multi-object frames get fully labeled. Add a human-review loop where
flagged frames feed a real label back into the dataset, closing this into
an active-learning cycle rather than ending at a flag. And test how
sensitive the flag/annotate decision is to the confidence threshold and to
`effort` level, across a larger batch with a harder ambiguity gradient than
one single "ambiguous" frame.

## If I joined Iacon Autonomics

*[Draft below -- this should be your own answer; I've sketched a direction
that follows naturally from this project, but the genuine version is
yours to write.]*

I'd want to work on the seam between an annotation harness like this one
and the model it's training data for -- specifically, closing the loop so
that frames the agent flags for review don't just sit in a queue, but feed
back into what the detector (or a learned model behind it) sees as
"ambiguous" next time. That's an active-learning problem as much as an
agent-harness problem, and it's exactly the kind of place where "did the
agent guess or did it know" stops being a nice property and starts being
the thing that determines whether your training data is trustworthy.
