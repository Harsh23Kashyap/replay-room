import hashlib
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent.parent
cases = json.loads((root/'inputs/cases.json').read_text())
records = json.loads((root/'results/first/records.json').read_text())
public = []
for case, record in zip(cases, records):
    arms = [{k:v for k,v in arm.items() if k != 'targets'} for arm in record['arms']]
    contributions = []
    for s in range(2):
        state = []
        for a in range(3):
            cell = []
            for t, block in enumerate(case['rounds']):
                indices = [t*96+j for j,r in enumerate(block['observations']) if r['state']==s and r['action']==a]
                obs = [r for r in block['observations'] if r['state']==s and r['action']==a]
                cell.append({'round':t,'count':len(indices),'raw_mean':math.fsum(r['advantage'] for r in obs)/len(obs) if obs else None,'means':[math.fsum(arm['targets'][j] for j in indices)/len(indices) if indices else None for arm in record['arms']],'weighted_sums':[math.fsum((1/case['rounds'][t]['observations'][j-t*96]['behavior'] if k==2 else 1)*arm['targets'][j] for j in indices) for k,arm in enumerate(record['arms'])],'weights':[math.fsum(1/case['rounds'][t]['observations'][j-t*96]['behavior'] if k==2 else 1 for j in indices) for k in range(3)]})
            state.append(cell)
        contributions.append(state)
    public.append({'id':case['id'],'seed':case['seed'],'epsilon':case['epsilon'],'rewards':case['rewards'],'arms':arms,'round_moments':record['round_moments'],'pooled_mean':record['pooled_mean'],'pooled_sample_std':record['pooled_sample_std'],'contributions':contributions})
data={'source':'https://github.com/InsultedByMaths/rda2c/tree/fab78459f9a84f0d9d212858faed252d172dd543','paper':'https://arxiv.org/abs/2610.04638v1','protocol_commit':'b1b8ea1','summary':json.loads((root/'results/first/summary.json').read_text()),'cases':public}
(root/'website/data.json').write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
print('Public projection:',len(public),'cases;', (root/'website/data.json').stat().st_size,'bytes')
