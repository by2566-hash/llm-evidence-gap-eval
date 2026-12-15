"""Read existing records and write the exact evidence behind the historical hypotheses."""
import json
from collections import Counter, defaultdict
from pathlib import Path
import sqlite3
import sys
import zipfile
from hashlib import sha256

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"diagnosis_attribution"))
import replay


def collect():
    keys,refs,attempts,drafts,source=replay.frozen()
    with zipfile.ZipFile(replay.ARCHIVE) as z:
        accepted={r["case_id"]:r["reference"]["acceptable_answers"] for r in
                  replay.lines(z.read("private/test_review_20261208/references.jsonl")) if r["option_id"] is None}
    by_family=Counter(); corrections=[]; preserved=[]; matches=0; answers=0
    for i,d in drafts.items():
        s=attempts[i,"structured"]["diagnosis"]; v=attempts[i,"identify_verify"]["diagnosis"]
        if s["decision"]=="ANSWER":
            answers+=1;matches+=int(d==s)
        delta=int(v["decision"]==refs[i])-int(d["decision"]==refs[i])
        by_family[keys[i][0]]+=delta
        if delta:corrections.append(dict(case=i,family=keys[i][0],delta=delta))
        if refs[i]=="ANSWER" and s["decision"]=="ANSWER" and v["decision"]=="ABSTAIN":
            preserved.append(dict(case=i,family=keys[i][0],alias_match=s["answer"].casefold() in
                                  [a.casefold() for a in accepted[i]]))
    repeats=defaultdict(list)
    for root in ("dev_full","flash_pilot_01","v4_pro_pilot","frozen_test_v4pro"):
        for p in sorted((replay.ROOT/"runs"/root).glob("**/attempts/*.json")):
            r=json.loads(p.read_bytes())
            for c in r.get("calls",[]):
                if c["stage"] in ("identify","verify","structured") and c.get("cached") is False:
                    repeats[c["key"]].append((p,r,c))
    pairs=[]
    for key,group in sorted(repeats.items()):
        if len(group)!=2 or group[0][2].get("elapsed_s")==group[1][2].get("elapsed_s"):continue
        obs=[];outputs=[]
        for p,r,c in group:
            uri=(p.parent.parent/"cache.db").resolve().as_uri()+"?mode=ro&immutable=1"
            with sqlite3.connect(uri,uri=True) as db:
                entry=db.execute("select reply from cache where key=?",(key,)).fetchone()
            if entry is None:break
            raw=json.loads(entry[0])["text"]; parsed=json.loads(raw); outputs.append(parsed)
            diag=parsed.get("diagnosis",parsed)
            passed=(any(x["stage"]=="verify" for x in r["calls"]) if c["stage"]=="identify"
                    else bool(r.get("diagnosis")))
            obs.append(dict(attempt_file=str(p.relative_to(replay.ROOT)),raw_sha256=sha256(raw.encode()).hexdigest(),
                            outcome=diag["decision"] if passed else "ERROR"))
        if len(obs)==2:
            pairs.append(dict(key=key,stage=group[0][2]["stage"],observations=obs,output_changed=outputs[0]!=outputs[1],
                              outcome_changed=obs[0]["outcome"]!=obs[1]["outcome"]))
    out=dict(source=source,verify_flips=corrections,
             leave_one_family_out={k:sum(by_family.values())-v for k,v in sorted(by_family.items())},
             structured_answers=answers,exact_verify_input_matches=matches,extra_answer_alias_checks=preserved,
             uncached_repeat_pairs=pairs,
             repeat_scope="exact request, two recorded misses at different elapsed times, both cached payloads readable; historical, mostly not Verify")
    assert (answers,matches,len(pairs),sum(r["output_changed"] for r in pairs),sum(r["outcome_changed"] for r in pairs))==(23,0,9,7,0)
    assert (len(corrections),sum(v["delta"] for v in corrections),len(preserved),sum(x["alias_match"] for x in preserved))==(5,3,6,6)
    return out


if __name__=="__main__":
    (HERE/"historical_evidence.json").write_text(json.dumps(collect(),ensure_ascii=False,indent=2)+"\n")
