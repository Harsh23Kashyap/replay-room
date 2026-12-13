import ast
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn


def native_namespace():
    tree = ast.parse(Path('vendor/rda2c_atari_gae.py').read_text())
    names = {'GPUReplayBuffer', 'update', 'compute_temperature_t', 'compute_kappa_t'}
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    namespace = {'torch': torch, 'nn': nn}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'native_isolation', 'exec'), namespace)
    normalization = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'adv_target' for t in n.targets) and isinstance(n.value, ast.BinOp))
    return namespace, compile(ast.Expression(normalization), 'native_normalization', 'eval')


class Table(nn.Module):
    def __init__(self):
        super().__init__()
        self.scores = nn.Parameter(torch.zeros((2, 3), dtype=torch.float64))
        self.values = nn.Parameter(torch.zeros(2, dtype=torch.float64))

    def advantage(self, obs):
        return self.scores[obs[:, 0].long()]

    def value(self, obs):
        return self.values[obs[:, 0].long()]


def softmax(scores, temperature):
    z = np.array(scores) / temperature
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def run_case(case, ns, normalization):
    rows = [r for block in case['rounds'] for r in block['observations']]
    raw = torch.tensor([r['advantage'] for r in rows], dtype=torch.float64)
    pooled = (raw - raw.mean()) / (raw.std() + 1e-8)
    rollout = torch.cat([eval(normalization, {'adv_flat': raw[t:t+96]}) for t in range(0, 384, 96)])
    obs = torch.tensor([[r['state']] for r in rows], dtype=torch.uint8)
    actions = torch.tensor([r['action'] for r in rows])
    behavior = np.array([r['behavior'] for r in rows])
    outputs = []
    for index, (arm, targets) in enumerate([('rollout', rollout), ('pooled', pooled), ('ips', pooled)]):
        torch.manual_seed(10000 + 3 * case['id'] + index)
        buffer = ns['GPUReplayBuffer'](384, (1,), 'cpu')
        for t in range(0, 384, 96):
            buffer.add(obs[t:t+96], actions[t:t+96], targets[t:t+96].float(), torch.zeros(96))
        assert buffer.size == 384 and buffer.pos == 0
        assert torch.equal(buffer.obs, obs) and torch.equal(buffer.actions, actions)
        assert torch.equal(buffer.targets, targets.float())
        sampled = buffer.sample(64)
        for so, sa, sy, sold in zip(*sampled):
            assert ((buffer.obs[:, 0] == so[0]) & (buffer.actions == sa) & (buffer.targets == sy) & (buffer.old_preds == sold)).any()
        y = buffer.targets.numpy().astype(float)
        scores, counts, ess = [], [], []
        for s in range(2):
            ss, cc, ee = [], [], []
            for a in range(3):
                mask = ((obs[:, 0].numpy() == s) & (actions.numpy() == a))
                w = 1 / behavior[mask] if arm == 'ips' else np.ones(mask.sum())
                ss.append(float(np.sum(w * y[mask]) / w.sum()) if w.size else 0.0)
                cc.append(int(mask.sum()))
                ee.append(float(w.sum() ** 2 / np.sum(w*w)) if w.size else 0.0)
            scores.append(ss); counts.append(cc); ess.append(ee)
        temperature = ns['compute_temperature_t'](5)
        probabilities = softmax(scores, temperature)
        value = float(np.sum(probabilities * np.array(case['rewards'])) / 2)
        model = Table()
        ns['agent'] = model
        ns['optimizer'] = torch.optim.SGD(model.parameters(), lr=0.1)
        loss = ns['update'](obs, torch.zeros(384), torch.zeros(384), obs, actions, buffer.targets, buffer.old_preds)
        outputs.append({'arm': arm, 'scores': scores, 'counts': counts, 'effective_samples': ess, 'probabilities': probabilities.tolist(), 'value': value, 'temperature': temperature, 'max_weight': float(max(1/behavior)) if arm == 'ips' else 1.0, 'targets': y.tolist(), 'native_loss': float(loss[1]), 'native_gradient_norm': float(loss[2]), 'native_step_scores': model.scores.detach().tolist(), 'native_step_note': 'IPS arm native step still uses unweighted native loss; its weighted target is a separate analytical diagnostic.' if arm == 'ips' else 'Unweighted native one-step update, not a converged fit.'})
    return {'id': case['id'], 'seed': case['seed'], 'epsilon': case['epsilon'], 'arms': outputs, 'round_moments': [{'mean': float(raw[t:t+96].mean()), 'sample_std': float(raw[t:t+96].std())} for t in range(0,384,96)], 'pooled_mean': float(raw.mean()), 'pooled_sample_std': float(raw.std())}


def summarize(records):
    primary = [r['arms'][1]['value'] - r['arms'][0]['value'] for r in records]
    secondary = [r['arms'][2]['value'] - r['arms'][0]['value'] for r in records]
    clusters = [sum(primary[s*4:(s+1)*4])/4 for s in range(32)]
    rng = random.Random(2317)
    boot = sorted(sum(rng.choices(clusters, k=32))/32 for _ in range(10000))
    def quantile(q):
        at = (len(boot)-1)*q; lo = math.floor(at); hi = math.ceil(at)
        return boot[lo] + (at-lo)*(boot[hi]-boot[lo])
    return {'cases': len(records), 'transitions': len(records)*384, 'native_updates': len(records)*3, 'primary_mean_value_delta': sum(clusters)/32, 'primary_seed_cluster_interval': [quantile(.025),quantile(.975)], 'case_wins': sum(d > 1e-12 for d in primary), 'case_ties': sum(abs(d) <= 1e-12 for d in primary), 'case_losses': sum(d < -1e-12 for d in primary), 'secondary_ips_mean_delta': sum(secondary)/len(secondary), 'missing_cells': sum(c == 0 for r in records for row in r['arms'][0]['counts'] for c in row), 'scope': 'Authored stationary two-state bandits; exact empirical regression targets and one native tabular update, not full Atari training.'}


if __name__ == '__main__':
    torch.set_num_threads(1)
    output = Path(sys.argv[1]); output.mkdir(parents=True, exist_ok=False)
    ns, normalization = native_namespace()
    ns['args'] = SimpleNamespace(rda_lambda=.005, beta=.6, clip_coef=1., vf_coef=0., max_grad_norm=1e9)
    cases = json.loads(Path('inputs/cases.json').read_text())
    records = [run_case(c, ns, normalization) for c in cases]
    for name, data in [('records.json', records), ('summary.json', summarize(records))]:
        (output/name).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    print(json.dumps(summarize(records), indent=2))
