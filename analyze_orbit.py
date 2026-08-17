import json
import math

with open(r'C:\Users\Amogh Shukla\Downloads\orbit_wars\agent_logs\log_28_3.json') as f:
    data = json.load(f)

steps = data['steps']
print(f"Total steps: {len(steps)}")

# Check step structure
step0 = steps[0]
if isinstance(step0, list):
    obs_key = step0[0]
else:
    obs_key = step0
print(f"Step 0 type: {type(step0)}, len: {len(step0) if isinstance(step0, list) else 'N/A'}")
print(f"Step 0 keys: {list(obs_key.keys())}")
