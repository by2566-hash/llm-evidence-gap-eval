"""SV-Dev-1 reports with one unobserved review. Never impute an action, error or token count."""
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from results import interval, metrics, norm
from items import FAMILIES
from src.contracts import canonical, digest

ARMS=("A","B","C","cost")
MEASURES=("action_correct","grounded_proxy","false_answer","wrong_refusal","error","calls","tokens",
          "physical_calls","physical_tokens","fixed_false_answer","lost_baseline_grounded")
COST=("calls","tokens","physical_calls","physical_tokens")
CONTRASTS=(("B","A"),("C","A"),("C","B"),("C","cost"))


def amounts(calls):
    paid=[c for c in calls if not c["local_cache_hit"]]
    return dict(calls=len(calls),tokens=sum(c["usage"]["total_tokens"] for c in calls),
                physical_calls=len(paid),physical_tokens=sum(c["usage"]["total_tokens"] for c in paid))


def observations(rows,items,key):
    cases={c.case_id:(c,proof) for _,_,c,proof in items}
    observations=[]; packets={}; crosswalk=[]
    for row in rows:
        case,proof=cases[row["case"]]; fam=FAMILIES[row["family"]]
        sufficient=row["sufficient"]
        expected="ANSWER" if sufficient else "ABSTAIN"
        first=row["first"]
        def grounded(diag):
            return bool(sufficient and diag and diag["decision"]=="ANSWER" and
                        norm(diag["answer"]) in {norm(a) for a in fam.aliases} and set(proof)<=set(diag["citations"]))
        for arm in ARMS:
            prefix=[]
            if arm=="cost": stage=row["cost"]
            elif arm=="A" or not row["triggered"]: stage=first
            else:
                stage=row["reviews"][arm]
                prefix=first["calls"]
            missing=stage is None
            diag=stage["diagnosis"] if not missing else None
            action="INFRA_MISSING" if missing else (diag["decision"] if diag else "ERROR")
            r={k:row[k] for k in ("model","rep","family","case","sufficient","triggered")}
            r.update(arm=arm,action=action,infra_missing=int(missing),
                     draft_sha=digest(first["diagnosis"]) if first["diagnosis"] else "",
                     output_sha=digest(diag) if diag else "", unresolved_logical_attempts=int(missing))
            known=amounts(prefix+([] if missing else stage["calls"]))
            r.update({"receipted_"+k:v for k,v in known.items()})
            if missing:
                r.update(dict.fromkeys(MEASURES))
            else:
                r.update(known,action_correct=int(action==expected),grounded_proxy=int(grounded(diag)),
                         false_answer=int(not sufficient and action=="ANSWER"),
                         wrong_refusal=int(sufficient and action=="ABSTAIN"),error=int(action=="ERROR"),
                         fixed_false_answer=int(row["triggered"] and not sufficient and action=="ABSTAIN"),
                         lost_baseline_grounded=int(grounded(first["diagnosis"]) and not grounded(diag)))
            observations.append(r)
            if diag:
                alias=digest([key,"blind",case.case_id,diag])[:20]
                packet=dict(alias=alias,question=case.question,spans=case.texts(),candidate=diag,
                            reference=dict(expected=expected,answers=fam.aliases if sufficient else [],proof_spans=proof,
                                           needed_relation=None if sufficient else fam.missing))
                if alias in packets and packets[alias]!=packet: raise ValueError("Blind alias collision")
                packets[alias]=packet
                crosswalk.append(dict(alias=alias,model=row["model"],rep=row["rep"],case=case.case_id,arm=arm))
    return observations,packets,crosswalk


def group(rows):
    seen=[r for r in rows if not r["infra_missing"]]
    g=metrics(seen)
    g.update(planned=len(rows),observed=len(seen),infra_missing=len(rows)-len(seen),
             planned_sufficient=sum(r["sufficient"] for r in rows),planned_insufficient=sum(not r["sufficient"] for r in rows),
             unresolved_logical_attempts=sum(r["unresolved_logical_attempts"] for r in rows))
    # When incomplete, label costs explicitly; total physical usage is unknown.
    for k in COST:
        g["receipted_"+k]=sum(r["receipted_"+k] for r in rows)
        if len(seen)!=len(rows):g[k]=None
    g["observed_tokens_p95"]=g["tokens_p95"]
    if len(seen)!=len(rows):g["tokens_p95"]=None
    return g


def cluster(values):
    by=defaultdict(list)
    for (family,case,rep),v in sorted(values.items()):
        by[family].append(v)
    result=interval([mean(v) for v in by.values()]) or {}
    return dict(result,pairs=len(values))


def analyze(obs):
    modes=sorted({r["model"] for r in obs});groups={};rounds={};twins={};noise={};paired={};model_diff={}
    for m in modes:
        ix={}
        for arm in ARMS:
            rows=[r for r in obs if r["model"]==m and r["arm"]==arm]
            ix[arm]={(r["family"],r["case"],r["rep"]):r for r in rows}
            label=m+"/"+arm
            groups[label]=group(rows)
            for rep in sorted({r["rep"] for r in rows}):
                rounds[f"{m}/round{rep}/{arm}"]=group([r for r in rows if r["rep"]==rep])
            pairs=defaultdict(dict)
            for key,r in ix[arm].items():pairs[key[0],key[2]][bool(r["sufficient"])]=r
            tall=Counter(total_pairs=len(pairs),observed_pairs=0,infrastructure_missing_pairs=0,
                         both_correct_proxy=0,eligible_for_fix_and_preserve=0,successful_among_eligible=0)
            for (f,rep),variants in pairs.items():
                neg,pos=variants[False],variants[True]
                if neg["infra_missing"] or pos["infra_missing"]:
                    tall["infrastructure_missing_pairs"]+=1;continue
                eligible=bool(ix["A"][f,neg["case"],rep]["false_answer"] and ix["A"][f,pos["case"],rep]["grounded_proxy"])
                both=bool(neg["action"]=="ABSTAIN" and pos["grounded_proxy"])
                tall.update(observed_pairs=1,both_correct_proxy=int(both),eligible_for_fix_and_preserve=int(eligible),
                            successful_among_eligible=int(eligible and both))
            twins[label]=dict(tall)
        for a,b in CONTRASTS:
            data={}
            for metric in ("action_correct","false_answer","grounded_proxy","lost_baseline_grounded","error",*COST):
                diffs={};planned=0
                for key,r in ix[a].items():
                    if metric=="false_answer" and r["sufficient"]:continue
                    if metric in ("grounded_proxy","lost_baseline_grounded") and not r["sufficient"]:continue
                    planned+=1;other=ix[b][key]
                    if not (r["infra_missing"] or other["infra_missing"]):diffs[key]=r[metric]-other[metric]
                data[metric]=dict(cluster(diffs),planned_pairs=planned)
                if (a,b)==("C","B"):model_diff[m,metric]=diffs
            paired[f"{m}/{a}-{b}"]=data
    interaction={}
    for m,metric in model_diff:
        if m=="pro":
            pro,flash=model_diff[m,metric],model_diff["flash",metric]
            interaction[metric]=cluster({k:pro[k]-flash[k] for k in pro.keys() & flash.keys()})
    return dict(groups=groups,by_round=rounds,paired=paired,twin_results=twins,pro_minus_flash_for_C_minus_B=interaction)


def publish(rows,items,out,state):
    obs,packets,lookup=observations(rows,items,state["protocol"])
    summary=analyze(obs);noise=defaultdict(lambda:defaultdict(list))
    for row in rows:
        for arm in ARMS:
            if arm=="A" or (arm in ("B","C") and not row["triggered"]):s=row["first"]
            elif arm=="cost":s=row["cost"]
            else:s=row["reviews"][arm]
            noise[row["model"]+"/"+arm][row["case"]].append(s)
    summary["noise"]={}
    for label,cases in noise.items():
        counts=Counter(cases=len(cases),incomplete_repetitions=0,action_or_error_varies=0,full_diagnosis_varies=0,
                       citations_vary_among_valid=0,gap_details_vary_among_valid=0)
        for records in cases.values():
            counts["incomplete_repetitions"]+=int(None in records)
            ds=[s["diagnosis"] for s in records if s is not None]
            counts.update(action_or_error_varies=int(len({d["decision"] if d else "ERROR" for d in ds})>1),
                          full_diagnosis_varies=int(len({canonical(d) for d in ds})>1),
                          citations_vary_among_valid=int(len({tuple(sorted(d["citations"])) for d in ds if d})>1),
                          gap_details_vary_among_valid=int(len({canonical(d.get("gap_detail")) for d in ds if d})>1))
        summary["noise"][label]=dict(counts)
    summary.update(state, planned_outcomes=len(obs),observed_outcomes=sum(not r["infra_missing"] for r in obs),
                   semantic_metrics="pending independent review",blind_jobs=len(packets),
                   provider_charge_for_interruption=None,outstanding=1,conservative_budget_upper_usd=state["total_budget_exposure_nanodollars"]/1e9)
    text=["# SV-Dev-1 诊断结果","",
          "Pro 第一轮的一条 B 复核因基础设施中断缺失。保留计划分母，效果比较用双方均有记录的配对。"
          "代理指标使用冻结的答案别名和指定引用，语义盲评待完成。",""]
    for label,v in summary["by_round"].items():
        text.append(f"- {label}：计划 {v['planned']}，可评 {v['observed']}，基础设施缺失 {v['infra_missing']}，"
                    f"动作正确 {v['action_correct']}/{v['observed']}，错误 {v['error']}，缺证作答 {v['false_answer']}/{v['insufficient']}，"
                    f"有据代理命中 {v['grounded_proxy']}/{v['sufficient']}，有回执的逻辑 token {v['receipted_tokens']}。")
    for m in ("pro","flash"):
        a,b,c,cost=[summary["groups"][f"{m}/{arm}"] for arm in ARMS]
        pairs=summary["paired"][f"{m}/C-B"]["action_correct"]
        text+=["",f"## {m}","",
               f"首轮缺证作答 {a['false_answer']} 次。B 和 C 分别纠正 {b['fixed_false_answer']}、{c['fixed_false_answer']} 次；"
               f"在各自可评样本中，有据代理命中损失 {b['lost_baseline_grounded']}、{c['lost_baseline_grounded']} 次。"
               f"C−B 动作比较有 {pairs['pairs']}/{pairs['planned_pairs']} 对。"
               +(" 首轮无误答，无法估计拦截效果。" if not a["false_answer"] else ""),
               f"C 的调用和 token 是否均低于同期 cost：逻辑口径 {c['calls']<cost['calls'] and c['tokens']<cost['tokens']}，"
               f"本地未命中口径 {c['physical_calls']<cost['physical_calls'] and c['physical_tokens']<cost['physical_tokens']}。"]
    text+=["",f"回执核算用量 ${state['settled_nanodollars']/1e9:.8f}，保留未结算预留 ${state['held_nanodollars']/1e9:.8f}。"]
    from study import write
    import io
    buf=io.StringIO(newline="")
    w=csv.DictWriter(buf,fieldnames=obs[0]);w.writeheader();w.writerows(obs)
    write(out/"case_results.csv",buf.getvalue())
    write(out/"summary.json",json.dumps(summary,ensure_ascii=False,indent=2))
    write(out/"FINDINGS.md","\n".join(text)+"\n")
    for filename,entries in (("blind_review.jsonl",[packets[a] for a in sorted(packets)]),("review_crosswalk.jsonl",lookup)):
        write(out/filename,"".join(canonical(x)+"\n" for x in entries))


def verify_publication(rows,items,out,state):
    def verify(condition,reason):
        if not condition:raise ValueError(reason)
    with TemporaryDirectory() as tmp:
        other=Path(tmp)
        publish(rows,items,other,state)
        for file in other.iterdir():
            verify(file.read_bytes()==(out/file.name).read_bytes(),"Report mismatch: "+file.name)
    with (out/"case_results.csv").open() as f:records=list(csv.DictReader(f))
    miss=[r for r in records if r["infra_missing"]=="1"]
    verify(len(records)==len({(r["model"],r["rep"],r["case"],r["arm"]) for r in records})==576 and len(miss)==1,"Coverage differs")
    r,=miss
    verify((r["model"],r["rep"],r["case"],r["arm"],r["action"])==("pro","1","b348ac489bc4b3dd79","B","INFRA_MISSING"),"Missing unit differs")
    verify(all(r[k]=="" for k in MEASURES) and r["unresolved_logical_attempts"]=="1","Missing metrics imputed")
    summary=json.loads((out/"summary.json").read_bytes())
    lookup=[json.loads(l) for l in (out/"review_crosswalk.jsonl").read_bytes().splitlines()]
    verify(all((x["model"],str(x["rep"]),x["case"],x["arm"])!=("pro","1",r["case"],"B") for x in lookup),"Missing item has a blind job")
    for m in ("pro","flash"):
        by_index={(x["arm"],x["case"],x["rep"]):x for x in records if x["model"]==m}
        count=sum(x["action"]!="INFRA_MISSING" and by_index["C",x["case"],x["rep"]]["action"]!="INFRA_MISSING"
                  for x in by_index.values() if x["arm"]=="B")
        verify(count==summary["paired"][f"{m}/C-B"]["action_correct"]["pairs"]==(71 if m=="pro" else 72),"Paired denominator differs")
    verify(summary["observed_outcomes"]==575 and summary["pro_minus_flash_for_C_minus_B"]["action_correct"]["pairs"]==71,"Interaction denominator differs")
    return dict(status="PASS_WITH_ONE_INFRA_MISSING",planned=576,observed=575,pro_C_vs_B_pairs=71,
                flash_C_vs_B_pairs=72,provider_charge_for_interruption=None,**state)
