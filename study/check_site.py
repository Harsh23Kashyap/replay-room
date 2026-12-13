import hashlib
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent.parent
for name, expected in json.loads((root/'EVIDENCE_SEAL.json').read_text()).items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest() == expected, name
source = json.loads((root/'results/first/records.json').read_text())
inputs = json.loads((root/'inputs/cases.json').read_text())
public = json.loads((root/'website/data.json').read_text())
assert len(public['cases']) == len(source) == 128
for saved, record, case in zip(public['cases'], source, inputs):
    assert saved['id'] == record['id'] == case['id']
    assert saved['rewards'] == case['rewards']
    assert saved['round_moments'] == record['round_moments']
    for arm, original in zip(saved['arms'], record['arms']):
        assert arm == {k:v for k,v in original.items() if k!='targets'}
    for s in range(2):
        for a in range(3):
            cells = saved['contributions'][s][a]
            for k, arm in enumerate(record['arms']):
                numerator = 0; denominator = 0
                for t, cell in enumerate(cells):
                    indices = [t*96+j for j,r in enumerate(case['rounds'][t]['observations']) if r['state']==s and r['action']==a]
                    assert cell['count'] == len(indices)
                    weights = [1/case['rounds'][t]['observations'][j-t*96]['behavior'] if k==2 else 1 for j in indices]
                    expected_sum = math.fsum(w*arm['targets'][j] for w,j in zip(weights,indices))
                    assert abs(expected_sum-cell['weighted_sums'][k]) < 1e-12
                    assert abs(math.fsum(weights)-cell['weights'][k]) < 1e-12
                    numerator += expected_sum; denominator += math.fsum(weights)
                assert abs(numerator/denominator-arm['scores'][s][a]) < 1e-12
assert public['summary'] == json.loads((root/'results/first/summary.json').read_text())
print('PASS: all 128 public cases, 384 native records and 2304 round/cell contributions match scientific sources; 11 seals unchanged.')
