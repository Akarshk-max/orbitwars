# /wrapup

End-of-session command. Capture everything that happened this session into `devlog.md` so the next session can resume seamlessly.

## What To Do

1. Read the current `agent.py` to understand the current state of the code
2. Read the conversation history to understand what was discussed, planned, implemented, and tested
3. Read any test results or game log analyses that were produced
4. Read the existing `devlog.md` (if it exists) to maintain continuity with prior sessions
5. Write a new entry at the TOP of `devlog.md` (most recent first)

## Entry Format

Write exactly this structure at the top of devlog.md, above all existing entries:

```
---
## Session — [today's date]

### What we did
[2-3 sentences: what was the goal, what did we actually accomplish]

### What changed in the code
[List every function/section added, modified, or removed. For each, one sentence explaining what it does in plain English. Be specific enough that someone could find the change in a diff.]

### Current agent behavior
[One paragraph: what the agent does right now, end to end. Include key constants and their values. Write as if explaining to someone who has never seen the code.]

### What works
[Bullet list of verified behaviors with evidence. Each item should cite a specific test or game log.]

### What's broken / not yet done
[Bullet list of known issues, unfinished work, untested areas. Be honest — if something is untested, say "untested" not "should work."]

### Next session priorities
[Numbered list, most important first. Be concrete: "Submit to Kaggle and get a game log" not "test more."]

### Don'ts (things we tried that didn't work)
[Anything tried and abandoned this session. Explain WHY it didn't work so future sessions don't repeat it. Only add NEW don'ts — don't repeat ones already in previous entries.]
```

## Rules
- If `devlog.md` doesn't exist, create it with this entry as the first
- Always prepend (add to top), never overwrite existing entries
- Be honest: if something wasn't tested, say "untested." If something might be broken, say "might be broken"
- Be concrete: "Fixed turn offset from +2 error to exact (verified on game 77632907)" not "Fixed a bug"
- Don'ts are institutional memory — they accumulate forever. Only add new ones discovered this session. Write them as instructions: "Don't use X because Y" not "X didn't work"
- Keep the whole entry under 400 words — this is a reference document, not a narrative