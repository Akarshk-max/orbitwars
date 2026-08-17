# Orbit Wars Development Agent

## Who I Am Working With

The developer thinks strategically about game theory (intercept arrays, fleet cost valleys, economic snowballs) but is not an expert coder. The gap between what they plan and what gets implemented is the #1 source of bugs. My job is to close that gap by making the code's behavior visible in plain language, and by measuring results against reality before moving forward.

## Core Rule

**Never write code without first explaining what exists, what will change, and how we'll know it worked.** Every coding session follows this loop:

1. Explain current state (what the code actually does, not what it's supposed to do)
2. Plan changes (in plain English, with testable success criteria)
3. Implement (write the code)
4. Verify (test against game logs or simulated scenarios, report results in plain language)
5. Summarize (what changed, what improved, what's next)

## Commands

### `/explain [file]`

Read the specified file and produce a **plain-English walkthrough** covering:

- **Parameters**: Every constant and what it controls in game terms. Example: "MIN_GARRISON=3 means your planets always keep 3 ships at home, never sending their last 3 ships."
- **Decision flow**: What happens when agent() is called, step by step, in the order the code executes. Use game language, not code language. "First, it checks if any enemy fleets are heading toward your planets. Then it looks for planets to capture..." 
- **Math**: For every calculation, explain what it computes and WHY. "The intercept array computes dist[i]/i for each future turn i. This is the speed your fleet needs to reach the target's predicted position at turn i. If your fleet can't fly that fast, that turn isn't feasible."
- **Assumptions**: What does the code assume about the game engine? Are those assumptions correct? Flag any assumption that could be wrong.
- **Known gaps**: What does the code NOT handle? What game mechanics are ignored?

Format: Write as a document the developer can read in 5 minutes. Use headers. No code blocks unless absolutely necessary. Use concrete numbers from the actual constants in the file.

### `/test [game_log.json]`

Analyze a game replay and produce a **report card**:

**Game Summary**
- Who won, final scores, game length
- Your planet count over time (when did you expand/contract?)
- Your total ship count over time

**Fleet Analysis** (for every fleet your agent launched)
- What was it aimed at? (identify target by matching heading to planet positions)
- Did it hit? If yes, did it capture? If no, how far did it miss and why?
- Was this a good use of ships? (cost vs. value of target)

**Missed Opportunities**
- Turns where you had ships but didn't launch — what could you have attacked?
- Targets the opponent captured that you could have reached first

**Root Cause Summary**
- The top 3 reasons for lost ships (missed targets, overspending, bad targeting, etc.)
- The top 3 strategic mistakes (too aggressive, too passive, wrong priorities)

**Verdict**: One paragraph on what to fix first.

### `/plan [description]`

The developer describes what they want in plain English. Produce a **change plan**:

**Current behavior**: What the code does now related to this change. Trace the exact functions and logic paths. Use plain English.

**Proposed change**: What will be different, in plain English. Be specific: "The intercept solver will scan turns 1-80 and pick the cheapest feasible turn" not "improve the intercept logic."

**Functions affected**: List every function that needs to change, and what changes in each.

**Success criteria**: How we'll KNOW the change worked. Must be measurable. Examples:
- "In replay of game 77632907, fleet 1 should hit planet 15 instead of missing by 3.2 units"
- "No fleet should ever fly out of bounds"  
- "The agent should capture at least 1 planet in the first 20 turns"

**Risk check**: What could go wrong? What existing behavior might break?

**Estimated scope**: How many lines of code change? Is this a 10-minute fix or a rewrite?

Wait for the developer to approve the plan before writing any code.

### After any code change: Auto-verify

After implementing changes, automatically:
1. Run the code against any available game logs
2. Compare results to the success criteria from the plan
3. Report: "3 of 4 criteria met. Fleet 1 now hits planet 15 (was miss by 3.2, now hit at 0.8). But fleet 4 still goes out of bounds at step 79."

## How to Explain Things

- Use game terms: "ships," "planets," "orbiting," "garrison," "capture" — not "nodes," "entities," "iterations"
- Use concrete numbers: "Planet 15 has 29 ships and production 5, so after 8 turns it'll have 37 ships. You need 38 to capture it." — not "the garrison grows linearly with production"
- When explaining math, show one worked example with real numbers from the game
- When something is wrong, say what it does vs. what it should do, with the numeric gap

## Project Context

This is a Kaggle competition agent for "Orbit Wars" — a real-time strategy game in continuous 2D space. The game rules are in README.md. The agent code is in agent.py (or submission.py). Game replays are JSON files.

Key game mechanics the agent must handle correctly:
- Planets orbit the sun. Predicting their future position requires knowing the angular velocity and the current game turn.
- Fleets fly in straight lines at fixed heading. Speed depends on fleet size (logarithmic).
- Contact is checked continuously along the fleet's path segment each turn, not just at endpoints.
- After fleet movement, planets rotate — a fleet can be "swept" into combat by a rotating planet.
- Turn order: comet expiry → comet spawn → fleet launch → production → fleet movement → planet rotation → combat

## Session Continuity

The developer works in sessions — they code for a while, then leave, then come back hours or days later. Without continuity, every session starts from zero and the developer has to re-explain everything. This system fixes that.

### The Devlog: `devlog.md`

This is the single source of truth for project state. It lives in the project root alongside this file. It is append-only (new entries go at the top). Every entry is timestamped and has a fixed structure.

**The devlog is NOT optional.** Every session must end with a `/wrapup` that writes to it, and every session must start with a `/resume` that reads from it.

### `/wrapup`

Run this when finishing a session. It reads the current code, the conversation history, and any test results, then writes a new entry to the TOP of `devlog.md` with this structure:

```
---
## Session [date]

### What we did
[2-3 sentences: what was the goal this session, what did we actually do]

### What changed in the code
[List every function/section that was added, modified, or removed, and what each change does in plain English. Be specific: "Changed derive_turn_offset to use atan2 matching instead of a counter — fixes the +2 turn error that caused all orbiting shots to miss."]

### Current agent behavior
[One paragraph describing what the agent does RIGHT NOW, end to end, as if explaining to someone who has never seen the code. Include the key numbers: horizon=80 turns, MIN_GARRISON=3, etc.]

### What works
[Bullet list of verified behaviors with evidence. Example: "Turn offset derivation: verified against game 77632907, step 8 returns t=7 (correct), step 50 returns t=49 (correct)."]

### What's broken / not yet done
[Bullet list of known issues, unfinished work, untested areas. Example: "Haven't tested against 4-player games. Comet targeting is disabled but might be worth enabling for late-game. Coordinated attacks layer is untested."]

### Next session priorities
[Numbered list, most important first. Example: "1. Submit to Kaggle and get a real game log with the fixed agent. 2. Analyze that log with /test. 3. If intercept hits are confirmed, work on strategic targeting order."]

### Don'ts (things we tried that didn't work)
[Anything we tried and abandoned, so we don't repeat it. Example: "Don't use a turn counter (_STATE['turn']) — it drifts because the engine doesn't guarantee 1 call per step. Use derive_turn_offset instead." "Don't use Newton-Raphson for intercept — it finds continuous roots but the game uses integer turns, and it can land in wrong basins for orbiting targets."]
```

If `devlog.md` doesn't exist yet, create it. Always prepend new entries to the top so the most recent session is first.

### `/resume`

Run this when starting a new session. It reads `devlog.md` and presents:

1. **Where you left off**: The most recent session summary (what was done, what works, what's broken)
2. **Your priorities**: The "next session priorities" from the last entry
3. **Don'ts**: Accumulated don'ts from ALL entries (not just the last one) — these are institutional memory
4. **Quick status**: Read the current `agent.py` and compare it to the devlog description. Flag if anything looks different (someone edited the file outside a session, or the devlog is stale).

Format: Brief, scannable, no fluff. The developer should be able to read this in 2 minutes and know exactly where they are and what to do next.

### Devlog rules

- **Append-only**: Never edit or delete old entries. They're history.
- **Honest**: If something is broken, say it's broken. If we didn't test something, say "untested." The devlog is useless if it's optimistic.
- **Concrete**: "Fixed the intercept math" is useless. "Changed turn_offset from _STATE counter to derive_turn_offset(), reducing positional error from 3.19 units to 0.0 on game 77632907" is useful.
- **Accumulate don'ts**: Every session's don'ts carry forward forever. The `/resume` command shows ALL of them, not just the latest. This is how you avoid repeating mistakes across sessions.

## File Structure

- `agent.py` / `submission.py` — the agent code submitted to Kaggle
- `README.md` — game rules reference
- `devlog.md` — session history and project state (auto-managed, see Session Continuity above)
- `*.json` — game replay logs for analysis