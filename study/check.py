import json
import math
import random
import struct
import sys
from pathlib import Path


def f32(x):
    return struct.unpack('f', struct.pack('f', x))[0]


def close(a, b, tol=2e-6):
    assert abs(a-b) < tol, (a,b)


cases = json.loads(Path('inputs/cases.json').read_text())
records = json.loads((Path(sys.argv[1])/'records.json').read_text())
assert len(cases) == len(records) == 128
primary = []
for case, rec in zip(cases, records):
    assert case['id'] == rec['id']
    for t, block in enumerate(case['rounds']):
        for s, policy in enumerate(block['policies']):
            order = sorted(range(3), key=lambda a: case['rewards'][s][a])
            preferred = order[(t+s)%3]
            for a, prob in enumerate(policy):
                close(prob, case['epsilon']/3 + (1-case['epsilon'] if a==preferred else 0),1e-12)
        for row in block['observations']:
            s, a = row['state'], row['action']
            baseline = math.fsum(p*r for p,r in zip(block['policies'][s],case['rewards'][s]))
            close(row['advantage'],case['rewards'][s][a]-baseline,1e-12)
            close(row['behavior'],block['policies'][s][a],1e-12)
    rows = [r for block in case['rounds'] for r in block['observations']]
    raw = [r['advantage'] for r in rows]
    def standardize(values):
        mean = math.fsum(values)/len(values)
        std = math.sqrt(math.fsum((y-mean)**2 for y in values)/(len(values)-1))
        return [f32((y-mean)/(std+1e-8)) for y in values]
    labels = [sum([standardize(raw[t:t+96]) for t in range(0,384,96)],[]), standardize(raw)]
    for i, arm in enumerate(rec['arms']):
        yy = labels[0 if i == 0 else 1]
        for y, saved in zip(yy, arm['targets']):close(y,saved,1e-7)
        ps = []
        for s in range(2):
            scores = []
            for a in range(3):
                indices = [j for j,r in enumerate(rows) if r['state']==s and r['action']==a]
                weights = [1/rows[j]['behavior'] if i==2 else 1 for j in indices]
                target = math.fsum(w*yy[j] for w,j in zip(weights,indices))/math.fsum(weights) if indices else 0
                close(target,arm['scores'][s][a])
                assert len(indices)==arm['counts'][s][a]
                close(.1*math.fsum(yy[j] for j in indices)/384,arm['native_step_scores'][s][a])
                ess = math.fsum(weights)**2/math.fsum(w*w for w in weights) if indices else 0
                close(ess,arm['effective_samples'][s][a])
                scores.append(target)
            z = [x/(.005+.6/5) for x in scores]
            ee = [math.exp(x-max(z)) for x in z]; pp=[v/math.fsum(ee) for v in ee]
            for p,saved in zip(pp,arm['probabilities'][s]):close(p,saved)
            ps.append(pp)
        val = math.fsum(ps[s][a]*case['rewards'][s][a] for s in range(2) for a in range(3))/2
        close(val,arm['value'])
        close(.5*math.fsum(y*y for y in yy)/384,arm['native_loss'])
    primary.append(rec['arms'][1]['value']-rec['arms'][0]['value'])
summary=json.loads((Path(sys.argv[1])/'summary.json').read_text())
clusters=[math.fsum(primary[s*4:(s+1)*4])/4 for s in range(32)]
close(math.fsum(clusters)/32,summary['primary_mean_value_delta'],1e-12)
rng=random.Random(2317)
bb=sorted(math.fsum(rng.choices(clusters,k=32))/32 for _ in range(10000))
for q,saved in zip([.025,.975],summary['primary_seed_cluster_interval']):
    at=(len(bb)-1)*q; lo=math.floor(at); hi=math.ceil(at)
    close(bb[lo]+(at-lo)*(bb[hi]-bb[lo]),saved,1e-12)
assert summary['case_wins']==sum(d>1e-12 for d in primary)
assert summary['case_losses']==sum(d < -1e-12 for d in primary)
assert summary['case_ties']==sum(abs(d)<=1e-12 for d in primary)
print('Independent scalar checker passed: 128 cases, 384 arm targets/policies/native steps and clustered primary interval.')
