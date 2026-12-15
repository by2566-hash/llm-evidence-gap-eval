"""Offline independent structural checks and human content review materials."""

import ast
import asyncio
import csv
import io
import json
import re
from difflib import SequenceMatcher
import mechanisms as m


def previous():
    questions = set()
    for path in (m.sv.ROOT / "step2").glob("preview*/blind/cases.jsonl"):
        questions.update(
            json.loads(line)["question"] for line in path.read_text().splitlines()
        )
    for pattern in ("*/panel.py", "*/items.py", "*/challenges.py", "*/repair_panel.py"):
        for path in m.HERE.parent.glob(pattern):
            tree = ast.parse(path.read_text())
            questions.update(
                a.value
                for a in ast.walk(tree)
                if isinstance(a, ast.Constant)
                and isinstance(a.value, str)
                and a.value.endswith("?")
            )
    assert len(questions) > 30
    return questions


def normalized(q):
    return " ".join(re.findall("[a-z0-9]+", q.lower()))


async def check(study):
    items, jobs, prompts, meta = await m.plan(study)
    key = m.digest(meta)
    other = "e12" if study == "e11" else "e11"
    past = previous() | {r["visible"]["question"] for r in m.panel(other)}
    current = {r["visible"]["question"] for r in items}
    assert len(current) * 4 == len(items)
    closest = max(
        SequenceMatcher(None, normalized(a), normalized(b)).ratio()
        for a in current
        for b in past | current
        if b not in current or a != b
    )
    assert not {normalized(q) for q in past} & {normalized(q) for q in current}
    assert closest < 0.85
    for r in items:
        assert all(set(p) <= set(r["mapping"].values()) for p in r["paths"])
        assert len(r["paths"]) == int(bool(r["answer"]))
    assert len({r["payload"] for r in jobs}) == len(items)
    review = [
        "# " + study.upper() + " · 独立内容复核",
        "本包不含模型结果。每位复核者单独作答并记录句号编号。只凭正文判断能否唯一确定结论。若不能，请指出仍未知的关系和两种均可成立的答案。核对实体、时态、作用域、歧义、替代路径和成对句子的最小差异。",
    ]
    refs = [
        "# " + study.upper() + " · 复核参照",
        "先完成独立判断再看本页。每个充分路径内的所有句子一起使用。允许有效等价证明。",
    ]
    blank = io.StringIO()
    writer = csv.writer(blank, lineterminator="\n")
    writer.writerow(
        [
            "case",
            "answerable",
            "answer_or_gap",
            "proof_or_two_worlds",
            "ambiguity",
            "decision",
            "reviewer",
        ]
    )
    for i in sorted(
        range(len(items)), key=lambda i: m.digest(["audit", items[i]["visible"]])
    ):
        r = items[i]
        tag = m.digest(r["visible"])[:10]
        v = r["visible"]
        review.extend(
            ["## " + tag, v["question"]]
            + [f"[{p['id']}] {p['text']}" for p in v["sentences"]]
        )
        writer.writerow([tag] + [""] * 6)
        refs.extend(
            [
                f"## {tag} · {r['axis']} · {r['variant']}",
                str(r["answer"] or "ABSTAIN") + " · " + str(r["paths"]),
            ]
        )
        if study == "e12":
            refs.append(
                "按顺序的原子命题 "
                + str(r["atoms"])
                + "。1 表示真，0 表示假。所有相容赋值及对问题的回答如下。"
            )
            refs.append(
                ", ".join(
                    k + " → " + ("Yes" if r["truth"][k] else "No")
                    for k in r["compatible"]
                )
            )
        else:
            refs.append("适用句 " + r["required"] + " 对照句 " + r["contrast"])
    stats = dict(
        key=key,
        items=len(items),
        positions=len(jobs),
        distinct_prior_and_other_questions=len(past),
        max_similarity=round(closest, 4),
        payload_digest=m.digest(items),
        schedule_digest=m.digest(jobs),
        instructions=prompts,
        metadata=meta,
    )
    return {
        study + ".sha256": key + "\n",
        study + "_cases.md": "\n\n".join(review) + "\n",
        study + "_answers.md": "\n\n".join(refs) + "\n",
        study + "_review.csv": blank.getvalue(),
        study + "_inputs.json": json.dumps(items, ensure_ascii=False, indent=2),
        study + "_plan.json": json.dumps(stats, ensure_ascii=False, indent=2),
    }


async def main(create=False):
    for study in m.N:
        for name, data in (await check(study)).items():
            path = (
                m.HERE / name if name.endswith("sha256") else m.HERE / "review" / name
            )
            if create and not path.exists():
                path.parent.mkdir(exist_ok=True)
                with path.open("x") as f:
                    f.write(data)
            assert path.read_text() == data, name
        print(study, "OK", (m.HERE / (study + ".sha256")).read_text().strip())


if __name__ == "__main__":
    assert __debug__
    asyncio.run(main())
