"""Post hoc fixed-response decomposition and exact discordant-pair checks.
Run after reproduce.py. Uses frozen indicators only, with no relabeling.
"""
from math import comb
import json
from reproduce import load, strict, good

if not __debug__:
    raise RuntimeError('Enable assertions')
families = range(1, 13)
diagnosis = load('diagnosis', 240)
repair = load('repair', 132)


def index(rows):
    assert len(rows) == 12
    result = {r['family']: r for r in rows}
    assert set(result) == set(families)
    return result


def gap_scores(method):
    rows = index([r for r in diagnosis if r['condition'] == 'incomplete' and r['method'] == method])
    return {i: int(strict(r)) for i, r in rows.items()}


def exact(left, right):
    """Two-sided exact conditional McNemar, unadjusted. Families are paired once."""
    wins = [i for i in families if right[i] > left[i]]
    losses = [i for i in families if right[i] < left[i]]
    n = len(wins) + len(losses)
    tail = sum(comb(n, j) for j in range(1 + min(len(wins), len(losses))))
    return dict(gains=wins, losses=losses, discordant=n, p=min(1., 2 * tail / 2**n))


def policy(arm):
    sample = index([r for r in repair if r['arm'] == arm and r['method'] == 'combined'])
    assert all(r['status'] == 'VALID' and r['answerer'] == 1 for r in sample.values())
    return sample


oracle = policy('oracle_recovery')
assert all(r['hit'] == 1 for r in oracle.values())
a = {i: int(good(oracle[i])) for i in families}
hits, rec = [], []
for arm in ('selector_without_gap', 'main_with_gap'):
    rows = policy(arm)
    hits.append({i: rows[i]['hit'] for i in families})
    rec.append({i: rows[i]['hit'] * int(good(rows[i])) for i in families})
    for i in families:
        if rows[i]['hit']:
            for field in ('action', 'correct', 'support'):
                assert rows[i][field] == oracle[i][field]
        assert rec[-1][i] == hits[-1][i] * a[i]

groups = {}
for value in (1, 0):
    ids = [i for i in families if a[i] == value]
    groups[str(value)] = dict(families=ids, hits_omitted=sum(hits[0][i] for i in ids),
        hits_included=sum(hits[1][i] for i in ids),
        gained=[i for i in ids if hits[1][i] > hits[0][i]],
        lost=[i for i in ids if hits[1][i] < hits[0][i]])
assert sum(rec[1].values()) - sum(rec[0].values()) == sum(
    (hits[1][i] - hits[0][i]) * a[i] for i in families)
print(json.dumps(dict(fixed_response=groups, original_gap=exact(gap_scores('certify_fixed'),
    gap_scores('combined')), selection=exact(*hits), recovery=exact(*rec)), indent=2))
