# /test

Analyze a game replay JSON file and produce a report card of your agent's performance.

## Input
The developer provides a game replay JSON file (from Kaggle). Parse it to identify which player is "you" (check `info.TeamNames` or ask the developer). The JSON has a `steps` array where each step contains observations and actions for each player.

## Analysis Steps

1. **Parse metadata**: config, player IDs, team names, total steps, final rewards (who won)
2. **Track ownership over time**: for each step, count planets and total ships per player
3. **Extract every action**: for each step, pull the action arrays (fleet launches) for your player
4. **Track every fleet**: follow each fleet from birth (first appearance in fleets array) to death (disappearance). Determine fate: hit a planet (combat), flew out of bounds, hit the sun, or still in flight at game end
5. **Verify intercepts**: for fleets that hit planets, check if they captured (planet changed owner) or bounced (insufficient ships)
6. **Find missed opportunities**: steps where you had ships but didn't launch, and could have afforded a target

## Output Structure

### Game Summary
- Who won, final scores, game length
- Your planet count at key moments (start, peak, end)
- Your total ship count trajectory (on planets + in fleets)

### Fleet Analysis
For every fleet your agent launched:
- Step launched, ships sent, source planet, heading angle
- What target it was aimed at (match heading to planet positions)
- Fate: HIT (planet id, captured yes/no, ships remaining) or MISS (how far off, why — wrong angle, target moved, out of bounds, sun collision)
- Verdict: GOOD (captured a valuable target), WASTEFUL (hit but didn't capture), or WASTED (missed entirely)

### Ship Accounting
- Total ships produced over the game
- Total ships launched in fleets
- Ships that resulted in captures (productive)
- Ships that missed or bounced (wasted)
- Ships sitting on planets at game end
- Waste percentage: wasted / launched

### Missed Opportunities
- Turns where you had 15+ idle ships and could have captured a nearby neutral
- Targets the opponent captured that you could have reached first (based on distance and ship count)

### Root Cause Summary
The top 3 reasons for lost ships, with evidence from the fleet analysis. Examples:
- "Intercept miss: 5 fleets aimed at orbiting targets missed because heading pointed at current position, not future position"
- "Underpowered: 3 fleets hit their targets but had fewer ships than the garrison"
- "Overspending: 2 fleets sent 40 ships when 25 would have captured"

### Verdict
One paragraph: what is the single most impactful thing to fix, and what would it change? Use numbers.

## Rules
- Show every fleet, not just the ones that failed — the developer needs to see what worked too
- Use concrete numbers everywhere: "missed by 3.2 units" not "missed by a significant margin"
- Compare to the opponent: "while you launched 10 times and captured 0 planets, the opponent launched 15 times and captured 8"
- If the game log doesn't contain enough information to determine something, say so rather than guessing
- Don't suggest code changes — that's for `/plan`. This command only reports what happened.