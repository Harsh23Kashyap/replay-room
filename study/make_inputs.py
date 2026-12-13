import hashlib
import json
import random
from pathlib import Path

cases = []
for seed in range(32):
    rng = random.Random(int.from_bytes(hashlib.sha256(f'replay-labels-v1/{seed}'.encode()).digest()[:8], 'big'))
    rewards = [[round(rng.uniform(-2, 2), 6) for _ in range(3)] for _ in range(2)]
    for epsilon in [0.05, 0.2, 0.5, 0.8]:
        rounds = []
        stream = random.Random(int.from_bytes(hashlib.sha256(f'replay-samples-v1/{seed}/{epsilon}'.encode()).digest()[:8], 'big'))
        for t in range(4):
            policies = []
            for s in range(2):
                order = sorted(range(3), key=lambda a: rewards[s][a])
                preferred = order[(t + s) % 3]
                policies.append([epsilon / 3 + (1 - epsilon if a == preferred else 0) for a in range(3)])
            observations = []
            for _ in range(96):
                s = stream.randrange(2)
                a = stream.choices(range(3), weights=policies[s])[0]
                baseline = sum(p * r for p, r in zip(policies[s], rewards[s]))
                observations.append({'state': s, 'action': a, 'advantage': rewards[s][a] - baseline, 'behavior': policies[s][a]})
            rounds.append({'policies': policies, 'observations': observations})
        cases.append({'id': len(cases), 'seed': seed, 'epsilon': epsilon, 'rewards': rewards, 'rounds': rounds})
Path('inputs/cases.json').write_text(json.dumps(cases, indent=2) + '\n')
