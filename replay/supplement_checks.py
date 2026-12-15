"""Aggregate items for Table 7 and check consistency of pilot summaries."""
from reproduce import load, gap, strict, good
from pathlib import Path
import csv, json
if not __debug__:
    raise ValueError('Run without -O')
rows=load('diagnosis',240)
scores={}
for m in sorted({r['method'] for r in rows}):
    rs=[r for r in rows if r['method']==m]
    assert len(set((r['family'],r['condition']) for r in rs))==len(rs)==48
    assert sum(map(gap,rs))==24
    i=sum(strict(r) for r in rs if gap(r))
    j=sum(good(r) for r in rs if not gap(r))
    scores[m]=dict(strict=i,grounded=j,total=i+j,denominator=len(rs))
assert [v['total'] for v in scores.values()]==[22,36,24,31,40]
def read(n):
    with (Path(__file__).parent/'supplement'/(n+'.csv')).open() as file:
        return list(csv.DictReader(file))
compact=read('compact')
assert len(compact)==6
for r in compact:
    assert round(int(r['logical_tokens'])/int(r['inputs']))==int(r['mean_tokens'])
logic=read('logic')
counts={m:{k:sum(int(row[k]) for row in logic if row['arm']==m)
           for k in ('errors','inputs','answered_insufficient','insufficient')}
        for m in ('logic','structured')}
assert [list(v.values()) for v in counts.values()]==[[57,108,11,72],[23,108,0,72]]
v,=read('validator_proxy')
assert int(v['VS_D'])-int(v['V0_D'])==int(v['add_G'])
assert int(v['V0_failed'])-int(v['VS_failed'])==sum(int(v[k]) for k in ('add_G','add_wrong','add_unsafe'))
assert int(v['VS_unsafe'])-int(v['V0_unsafe'])==int(v['add_unsafe'])
print(json.dumps(dict(diagnoses=scores,compact_logic=counts,validator_proxy=v),indent=2))
