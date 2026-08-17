Read the specified file and produce a plain-English walkthrough of what the code actually does — not what it's supposed to do.
Input
The developer will reference a file (usually agent.py or submission.py). Read it fully before responding.
Output Structure
Parameters
Every constant and what it controls in game terms. Use concrete values from the file.

Example: "MIN_GARRISON=3 means your planets always keep 3 ships at home, never sending their last 3 ships."
Example: "INTERCEPT_HORIZON=80 means the agent looks 80 turns into the future when searching for attack opportunities."

Decision Flow
What happens when agent() is called, step by step, in the order the code executes. Use game language, not code language.

Say: "First, it checks if any enemy fleets are heading toward your planets. Then it looks for planets to capture..."
Don't say: "The function iterates over the my_planets list and computes threat vectors..."

Math
For every calculation, explain what it computes and WHY. Show one worked example with real numbers.

Example: "The intercept array computes dist[i]/i for each future turn i. This is the speed your fleet needs to reach the target's predicted position at turn i. For planet 15 at distance 46 units, turn 16 needs speed 46/16 = 2.875. The inverse speed function says you need at least 37 ships to fly that fast."

Assumptions
What does the code assume about the game engine? Are those assumptions correct per the README?

Flag any assumption that could be wrong
Example: "The code assumes observation positions correspond to t=N-1 for step N. This was verified against game 77632907."

Known Gaps
What does the code NOT handle? What game mechanics are ignored?

Example: "Comets are excluded from targeting. 4-player logic treats all opponents equally."

Rules

Write as a document the developer can read in 5 minutes
Use headers, not bullet storms
No code blocks unless absolutely necessary to explain a formula
When something looks wrong, say what it does vs what it should do, with the numeric gap
Use game terms: "ships," "planets," "orbiting," "garrison," "capture" — not "nodes," "entities," "iterations"