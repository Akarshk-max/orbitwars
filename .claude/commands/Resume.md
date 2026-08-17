# /resume

Start-of-session command. Read the project state and brief the developer so they can pick up exactly where they left off.

## What To Do

1. Read `devlog.md` — this is the source of truth for project state
2. Read the current `agent.py` to verify it matches the devlog's description
3. Present a brief, scannable status report

## Output Structure

### Where You Left Off
From the MOST RECENT devlog entry:
- What was done last session (1-2 sentences)
- What currently works (brief list)
- What's broken or unfinished (brief list)

### Your Priorities
The "Next session priorities" from the most recent devlog entry, presented as a numbered list. If the developer didn't specify priorities, suggest the most impactful next step based on the "What's broken" section.

### Don'ts — Accumulated Lessons
Collect ALL don'ts from ALL devlog entries (not just the most recent). Present them as a single list. These are institutional memory — patterns that failed and should not be repeated.

Format each as a clear instruction:
- "Don't use `_STATE['turn']` counter — drifts because observation at step N shows t=N-1. Use `derive_turn_offset()` instead."
- "Don't use Newton-Raphson for intercept — wrong basin convergence on orbiting targets."

### Staleness Check
Compare the current `agent.py` against the most recent devlog description:
- If they match: "Code matches devlog — ready to go."
- If they differ: "WARNING: agent.py has been modified since the last /wrapup. Changes detected in [list functions]. The devlog may be stale — consider running /explain to understand the current state."

## Rules
- Keep the whole output under 300 words — this is a briefing, not a report
- Don't suggest changes or write code — just present the current state
- If devlog.md doesn't exist, say so and suggest running `/explain agent.py` first to establish a baseline, then `/wrapup` to create the initial devlog
- The developer should be able to read this in 2 minutes and know exactly what to do
- Present don'ts from ALL sessions, deduplicated — if two sessions recorded the same don't, show it once