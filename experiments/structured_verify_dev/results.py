"""Paired estimates at the family level; all planned items remain in the denominator."""
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from statistics import mean

from items import FAMILIES
from src.contracts import canonical, digest


def norm(text):
    return " ".join(re.findall(r"\w+",(text or "").casefold()))


def stage_values(row, arm):
    if arm=="cost": return row["cost"], row["cost"]["calls"]
    first=row["first"]
    if arm=="A" or not row["triggered"]: return first,first["calls"]
    review=row["reviews"][arm]
    if review["draft_sha"] != digest(first["diagnosis"]):
        raise ValueError("A/B/C do not share a draft")
    return review, first["calls"]+review["calls"]


def metrics(records):
    counts=Counter()
    for r in records:
        for k in ("action_correct","grounded_proxy","false_answer","wrong_refusal","error","calls","tokens",
                  "physical_calls","physical_tokens","fixed_false_answer","lost_baseline_grounded","triggered"):
            counts[k]+=r[k]
    return dict(counts,planned=len(records),sufficient=sum(r["sufficient"] for r in records),
                insufficient=sum(not r["sufficient"] for r in records),
                tokens_p95=sorted(r["tokens"] for r in records)[math.ceil(.95*len(records))-1])


def interval(values):
    if not values: return None
    rng=random.Random(71163)
    draws=sorted(mean(rng.choices(values,k=len(values))) for _ in range(3000))
    return dict(mean=mean(values),family_bootstrap_descriptive_95=[draws[74],draws[2924]],families=len(values))


def summarize(rows, items, out, key):
    cases={case.case_id:(case,proof) for _,_,case,proof in items}
    per=[]; packets={}; lookup=[]; arm_names=("A","B","C","cost")
    groups=defaultdict(list); repeats=defaultdict(list)
    for row in rows:
        case,proof=cases[row["case"]]; family=FAMILIES[row["family"]]
        gold="ANSWER" if row["sufficient"] else "ABSTAIN"
        alias_set={norm(v) for v in family.aliases}
        for arm in arm_names:
            stage,calls=stage_values(row,arm); diag=stage["diagnosis"]
            action=diag["decision"] if diag else "ERROR"
            a=row["first"]["diagnosis"] or {}
            def grounded(d):
                return bool(row["sufficient"] and d and d["decision"]=="ANSWER" and
                            norm(d["answer"]) in alias_set and set(proof)<=set(d["citations"]))
            physical=[c for c in calls if not c["local_cache_hit"]]
            r=dict(model=row["model"],rep=row["rep"],family=row["family"],case=row["case"],arm=arm,
                   sufficient=row["sufficient"],triggered=int(row["triggered"]),action=action,
                   draft_sha=digest(a) if a else "", output_sha=digest(diag) if diag else "",
                   action_correct=int(action==gold),grounded_proxy=int(grounded(diag)),
                   false_answer=int(action=="ANSWER" and gold=="ABSTAIN"),
                   wrong_refusal=int(action=="ABSTAIN" and gold=="ANSWER"),error=int(action=="ERROR"),
                   fixed_false_answer=int(a.get("decision")=="ANSWER" and gold=="ABSTAIN" and action=="ABSTAIN"),
                   lost_baseline_grounded=int(grounded(a) and not grounded(diag)),calls=len(calls),
                   tokens=sum(c["usage"]["total_tokens"] for c in calls),physical_calls=len(physical),
                   physical_tokens=sum(c["usage"]["total_tokens"] for c in physical))
            per.append(r);groups[row["model"],row["rep"],arm].append(r)
            repeats[row["model"],row["case"],arm].append((action,diag))
            if diag is not None:
                alias=digest([key,"blind",row["case"],diag])[:20]
                packet=dict(alias=alias,question=case.question,spans=case.texts(),candidate=diag,
                            reference=dict(expected=gold,answers=family.aliases if row["sufficient"] else [],
                                           proof_spans=proof,needed_relation=family.missing if not row["sufficient"] else None))
                assert alias not in packets or packet==packets[alias]
                packets[alias]=packet
                lookup.append(dict(alias=alias,model=row["model"],rep=row["rep"],case=row["case"],arm=arm))
    with (out/"case_results.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=per[0]);w.writeheader();w.writerows(per)
    for name,data in (("blind_review.jsonl",[packets[a] for a in sorted(packets)]),("review_crosswalk.jsonl",lookup)):
        (out/name).write_text("".join(canonical(v)+"\n" for v in data))
    overall={}; paired={}; group_log={}; noise={}; twin_results={}; family_contrasts={}
    for model in sorted({r["model"] for r in per}):
        indexed={}
        for arm in arm_names:
            data=[r for r in per if r["model"]==model and r["arm"]==arm]
            indexed[arm]={(r["family"],r["case"],r["rep"]):r for r in data}
            overall[f"{model}/{arm}"]=metrics(data)
            twins=defaultdict(dict)
            for r in data:
                twins[r["family"],r["rep"]][r["sufficient"]]=r
            totals=Counter(total_pairs=0,both_correct_proxy=0,eligible_for_fix_and_preserve=0,successful_among_eligible=0)
            for twin in twins.values():
                missing,full=twin[False],twin[True]
                base_missing=indexed["A"][missing["family"],missing["case"],missing["rep"]]
                base_full=indexed["A"][full["family"],full["case"],full["rep"]]
                eligible=bool(base_missing["false_answer"] and base_full["grounded_proxy"])
                both=bool(missing["action"]=="ABSTAIN" and full["grounded_proxy"])
                totals.update(total_pairs=1,both_correct_proxy=int(both),eligible_for_fix_and_preserve=int(eligible),
                              successful_among_eligible=int(eligible and both))
            twin_results[f"{model}/{arm}"]=dict(totals)
        for a,b in (("B","A"),("C","A"),("C","B"),("C","cost")):
            contrasts={}
            for metric in ("action_correct","false_answer","grounded_proxy","lost_baseline_grounded",
                           "error","tokens","physical_tokens","calls","physical_calls"):
                by_fam=defaultdict(list)
                for idx,r in indexed[a].items():
                    if metric=="false_answer" and r["sufficient"]:continue
                    if metric in ("grounded_proxy","lost_baseline_grounded") and not r["sufficient"]:continue
                    by_fam[idx[0]].append(r[metric]-indexed[b][idx][metric])
                family_means={f:mean(v) for f,v in by_fam.items()}
                contrasts[metric]=interval(list(family_means.values()))
                if (a,b)==("C","B"):
                    family_contrasts[model,metric]=family_means
            paired[f"{model}/{a}-{b}"]=contrasts
        for (m,rep,arm),group in sorted(groups.items()):
            if m==model:group_log[f"{m}/round{rep}/{arm}"]=metrics(group)
        for arm in arm_names:
            obs=[v for (m,_,a),v in repeats.items() if (m,a)==(model,arm)]
            noise[f"{model}/{arm}"]={
                "cases":len(obs),"action_or_error_varies":sum(len({a for a,_ in v})>1 for v in obs),
                "full_diagnosis_varies":sum(len({canonical(d) for _,d in v})>1 for v in obs),
                "citations_vary_among_valid":sum(len({tuple(sorted(d["citations"])) for _,d in v if d})>1 for v in obs),
                "gap_details_vary_among_valid":sum(len({canonical(d.get("gap_detail")) for _,d in v if d})>1 for v in obs)}
    findings=["# 每组实测结果","", "分母包括执行错误。有据答案为答案别名与指定引用同时命中的代理指标。",""]
    for group,r in group_log.items():
        findings.append(f"- {group}：{r['action_correct']}/{r['planned']} 个动作正确，"
                        f"缺证作答 {r['false_answer']}/{r['insufficient']}，正确答案且引用命中 "
                        f"{r['grounded_proxy']}/{r['sufficient']}，错误 {r['error']}，"
                        f"逻辑调用 {r['calls']}，token {r['tokens']}。")
    for model in sorted({r["model"] for r in per}):
        a,b,c,cost=(overall[f"{model}/{arm}"] for arm in arm_names)
        findings.extend(["",f"## {model}","",f"首轮发生 {a['false_answer']} 次缺证作答。普通重读纠正 "
                    f"{b['fixed_false_answer']} 次，质疑复核纠正 {c['fixed_false_answer']} 次。"
                    f"两种复核分别损失 {b['lost_baseline_grounded']} 和 {c['lost_baseline_grounded']} 个首轮有据代理命中。",
                    "首轮未发生缺证作答，本模型在本面板上无法检验拦截收益。" if a['false_answer']==0 else
                    "请结合 summary.json 中的题族配对差异和盲评核对。"])
        for ckey,tkey,kind in (("calls","tokens","逻辑"),("physical_calls","physical_tokens","未命中本地缓存")):
            ok=c[ckey]<cost[ckey] and c[tkey]<cost[tkey]
            findings.append(f"{kind}口径下 C 的调用与 token 是否均严格低于同期 certify_fixed：{ok}。")
    interactions={}
    if {"pro","flash"} <= {m for m,_ in family_contrasts}:
        for m,metric in family_contrasts:
            if m=="pro":
                pro,flash=family_contrasts["pro",metric],family_contrasts["flash",metric]
                assert pro.keys()==flash.keys()
                interactions[metric]=interval([pro[f]-flash[f] for f in sorted(pro)])
    for group,v in twin_results.items():
        findings.append(f"{group} 在首轮同时出现负例误答、正例有据代理命中的题族轮次中，"
                        f"纠错并保住正例为 {v['successful_among_eligible']}/{v['eligible_for_fix_and_preserve']}。"
                        + ("当组没有可检验的配对。" if not v['eligible_for_fix_and_preserve'] else ""))
    (out/"FINDINGS.md").write_text("\n".join(findings)+"\n")
    return dict(groups=overall,by_round=group_log,paired=paired,noise=noise,twin_results=twin_results,
                pro_minus_flash_for_C_minus_B=interactions,semantic_metrics="pending independent review",
                blind_jobs=len(packets),planned_outcomes=len(per))
