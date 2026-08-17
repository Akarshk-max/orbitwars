# /plan

The developer describes what they want to change in plain English. Produce a structured change plan. Do NOT write any code until the developer approves the plan.

## Input
A plain-English description of the desired change. Examples:
- "I want to never miss orbiting targets"
- "Make the agent prioritize high-production planets"
- "Add comet interception"

## Before Writing the Plan
1. Read the current `agent.py` (or `submission.py`)
2. Read `devlog.md` if it exists — check the Don'ts section to avoid repeating past mistakes
3. Read `README.md` for game rules relevant to the change

## Output Structure

### Current Behavior
What the code does NOW related to this change. Trace the exact functions and logic paths involved. Use plain English with concrete numbers.
- Example: "Right now the intercept solver scans turns 1-80. For each turn i, it computes the target's projected position and the fleet cost as max(intercept_ships, base_ships). It picks the cheapest feasible turn. But it doesn't account for enemy fleets that might arrive at the target first."

### Proposed Change
What will be different, in plain English. Be specific and concrete.
- Say: "Add a check in compute_intercept_arrays that detects enemy fleets heading toward the same target. If an enemy fleet will arrive before ours, skip that target."
- Don't say: "Improve the targeting logic to be smarter about enemy threats."

### Functions Affected
List every function that needs to change, and what changes in each. One sentence per function.

### Success Criteria
How we'll KNOW the change worked. Every criterion must be measurable and testable. Examples:
- "In replay of game 77632907, fleet 1 should hit planet 15 instead of missing by 3.2 units"
- "No fleet should ever fly out of bounds"
- "The agent should capture at least 1 planet in the first 20 turns"
- "Average time to first capture should drop below 15 turns across 5 test games"

### Risk Check
What could go wrong? What existing behavior might break? Be specific:
- "If we skip targets with incoming enemy fleets, we might never attack defended planets"
- "The enemy fleet detection uses heading-matching which has a 0.35 radian tolerance — could produce false positives on distant fleets"

### Don'ts Check
Cross-reference with the accumulated don'ts from devlog.md. If the proposed change risks repeating a known bad approach, flag it explicitly:
- "WARNING: This approach uses a continuous solver, which we previously found causes basin-of-convergence issues on orbiting targets (see devlog session May 28). Consider using the integer scan instead."

### Estimated Scope
- How many lines of code change?
- How many functions affected?
- Is this a 10-minute fix, a 1-hour refactor, or a rewrite?

## Rules
- Do NOT write code. Only write the plan.
- Wait for the developer to say "approved" or "go ahead" before implementing anything
- If the developer's request is vague ("make it better"), ask ONE clarifying question, then proceed with the most likely interpretation
- If the change conflicts with a Don't from the devlog, highlight this prominently and ask if they want to proceed anyway
- Always include success criteria — a plan without measurable success criteria is not a plan