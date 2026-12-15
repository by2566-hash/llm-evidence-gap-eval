"""Separate offline acceptance of saved groups, request lineage, costs and published counts."""
import csv
import json

import run
from src.contracts import Diagnosis, canonical, digest


def audit(out, key, items, models, rounds):
    expected=len(items)*len(models)*len(rounds)
    if not (out/"summary.json").exists():
        return {"status":"INCOMPLETE" if out.exists() else "NOT_RUN","summary_available":False,
                "completed_stage_files":sum(1 for _ in out.glob("*/round-*/*/*/result.json")),
                "planned_shared_drafts":expected}
    summary=json.loads((out/"summary.json").read_bytes())
    assert summary["protocol"]==key and summary["planned_outcomes"]==4*expected
    with (out/"case_results.csv").open() as f:
        long=list(csv.DictReader(f))
    table={(v["model"],int(v["rep"]),v["case"],v["arm"]):v for v in long}
    assert len(table)==len(long)==4*expected
    actual_cost=0; review_calls=0; first_errors=0; fingerprint_sets={}
    for model in models:
        cfg=run.MODELS[model]
        for rep in rounds:
            for _,sufficient,case,_ in items:
                base=out/model/f"round-{rep}"/case.case_id
                first=json.loads((base/"A/result.json").read_bytes())
                draft=first["diagnosis"]
                triggered=bool(draft and draft["decision"]=="ANSWER")
                first_errors+=int(draft is None)
                for arm in ("A","B","C","cost"):
                    path=base/arm/"result.json"
                    inherited=arm in ("B","C") and not triggered
                    assert path.exists()!=inherited
                    stored=first if inherited else json.loads(path.read_bytes())
                    assert (stored["protocol"],stored["case"],stored["input_sha"])==(key,case.case_id,digest(case))
                    assert stored["arm"]==("A" if inherited else arm)
                    if arm in ("B","C") and not inherited:
                        assert stored["draft_sha"]==digest(draft) and len(stored["calls"])==1
                        review_calls+=1
                    elif not inherited: assert stored["draft_sha"] is None
                    d=stored["diagnosis"]; action="ERROR"
                    if d is not None:
                        Diagnosis.model_validate(d).check(case)
                        assert stored["error"] is None
                        action=d["decision"]
                    else: assert stored["error"]
                    if not inherited:
                        raw_paths=sorted((path.parent/"calls").glob("*.json"))
                        assert len(raw_paths)==len(stored["calls"]) and raw_paths
                        for file,call in zip(raw_paths,stored["calls"],strict=True):
                            raw=json.loads(file.read_bytes())
                            assert all(raw[k]==v for k,v in call.items())
                            if arm in ("A","B","C"):
                                assert not raw["local_cache_hit"]
                            if arm in ("B","C") and d is not None:
                                assert Diagnosis.model_validate(raw["value"]).model_dump(mode="json")==d
                            if arm=="A" and d is not None:
                                assert raw["value"]["diagnosis"]["decision"]==action
                                assert stored["checklist"]["diagnosis"]==d
                            u=raw["usage"]
                            assert u["total_tokens"]==u["prompt_tokens"]+u["completion_tokens"]
                            if not raw["local_cache_hit"]:
                                inp,resp,_=run.PRICES[cfg.model]
                                actual_cost+=inp*u["prompt_tokens"]+resp*u["completion_tokens"]
                                fingerprint_sets.setdefault(model,set()).add((raw.get("server_model"),raw.get("fingerprint")))
                    unit=table[model,rep,case.case_id,arm]
                    c=stored["calls"]+(first["calls"] if arm in ("B","C") and triggered else [])
                    assert unit["action"]==action and int(unit["error"])==(d is None)
                    assert int(unit["calls"])==len(c) and int(unit["tokens"])==sum(x["usage"]["total_tokens"] for x in c)
                    assert int(unit["action_correct"])==(action==("ANSWER" if sufficient else "ABSTAIN"))
                    assert int(unit["physical_calls"])==sum(not x["local_cache_hit"] for x in c)
    paid,held=run.get_budget(out/"budget.sqlite3")
    assert actual_cost==paid and held==summary["outstanding"]==0 and paid==round(summary["conservative_usd"]*1e9)
    for name,data in summary["by_round"].items():
        model,rep,arm=name.split("/")
        rr=[v for v in long if v["model"]==model and "round"+v["rep"]==rep and v["arm"]==arm]
        assert data["planned"]==len(rr)==len(items)
        for metric in ("calls","tokens","physical_calls","physical_tokens","action_correct","wrong_refusal",
                       "false_answer","error","grounded_proxy","fixed_false_answer","lost_baseline_grounded"):
            assert data[metric]==sum(int(v[metric]) for v in rr)
    assert not list(out.rglob("*.pending"))
    return dict(status="PASS",shared_drafts=expected,initial_errors=first_errors,unique_reviews=review_calls,
                verified_outcomes=len(long),recorded_conservative_usd=paid/1e9,
                server_versions={k:sorted([list(x) for x in v],key=canonical) for k,v in fingerprint_sets.items()})


if __name__=="__main__":
    key=run.identity()
    if key!=(run.HERE/"protocol.sha256").read_text().strip():raise SystemExit("Protocol mismatch")
    out=run.ROOT/"runs"/"structured_verify_dev"/key
    print(json.dumps(audit(out,key,run.preflight(),run.MODELS,run.ROUNDS),indent=2))
