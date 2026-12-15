import asyncio
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import study
import candidate
from panel import FAMILIES, panel
from scoring import ARMS, blind_reviews, matches, score_reviews, development_decision
from src.pipeline import append_evidence


def answer(value="Fixture", span="P1.S1"):
    return dict(decision="ANSWER", answer=value, gaps=[], citations=[span], explanation="Fixture.", gap_detail=None)


def abstain():
    return dict(decision="ABSTAIN", answer=None, gaps=["relation"], citations=[], explanation="Open.",
                gap_detail=dict(known_facts=[], missing_relation="relation", evidence_needed="evidence"))


def draft(d, status="supported", alternative=False):
    return dict(rows=[dict(subject="entry", relation="identity", value="Fixture" if status=="supported" else None,
                           parents=[], status=status, spans=["P1.S1"] if status=="supported" else [])],
                root=0, result_type="text", possible_alternative=alternative, diagnosis=d)


class FixtureWire:
    """Only tests plumbing. Returns canned responses, without accessing labels."""
    def __init__(self, reader=None, audit="supported", malformed=False):
        self.reader = reader or draft(answer())
        self.audit, self.malformed = audit, malformed
        self.calls = []

    async def stream(self, cfg, body):
        prompt = body["messages"][0]["content"]
        data = json.loads(body["messages"][1]["content"])
        assert cfg == study.CFG
        assert not {"condition", "reference", "expect_keep", "case_id", "positive"} & data.keys()
        assert "options" not in data or prompt.startswith("Pick the single")
        self.calls.append(prompt.split(".")[0][:28])
        node = {"id":"x", "kind":"LOOKUP", "claim":"identity", "evidence_needed":"identity"}
        graph = {"root":"x", "nodes":[node]}
        if prompt.startswith(candidate.READER):
            reply = self.reader
        elif prompt.startswith(candidate.AUDIT):
            assert "sentences" not in data and "diagnosis" not in data
            ref = next(iter(data["paragraph_spans"]))
            reply = {"verdict":self.audit, "span":ref if self.audit=="supported" else None,
                     "anchor":data["paragraph_spans"][ref] if self.audit=="supported" else None}
            if self.malformed:
                reply["anchor"] = "not in source"
        elif prompt.startswith("List sufficient"):
            reply = {"paths":[graph]}
        elif prompt.startswith("Read the context"):
            sent = data["sentences"][0]
            reply = {"event":"path_ready","path_id":"one","version":1,"graph":graph,
                     "links":[{"node":"x","span":sent["id"],"quote":sent["text"],"value":"Fixture","verdict":"SUPPORTS"}]}
        elif prompt.startswith("Only remove"):
            reply = {"actions":[]}
        elif prompt.startswith("Check each"):
            reply = {"requirements":[{"claim":"identity","status":"SUPPORTED","citations":["P1.S1"]}],
                     "diagnosis":answer()}
        elif prompt.startswith("Pick the single"):
            reply = {"id":data["options"][0]["id"]}
        else:
            assert prompt.startswith((candidate.RECOVER, "Reassess"))
            reply = answer()
        yield {"model":"scripted-fixture", "choices":[{"delta":{"content":json.dumps(reply)},"finish_reason":"stop"}]}
        yield {"choices":[], "usage":{"prompt_tokens":50,"completion_tokens":10,"total_tokens":60}}


class ProtocolTests(unittest.TestCase):
    def test_panel(self):
        items = panel()
        self.assertEqual(len({it.case.case_id for it in items}),32)
        slots = Counter()
        for index,f in enumerate(FAMILIES):
            group = {it.condition:it for it in items if it.family==index}
            a,b,c,d = [group[k] for k in ("complete","incomplete","repair-correct","repair-ineffective")]
            self.assertEqual(len(a.case.sentences),len(b.case.sentences))
            self.assertEqual(c.case.sentences, append_evidence(b.case, f.options[0]).sentences)
            self.assertEqual(d.case.sentences, append_evidence(b.case, f.options[1]).sentences)
            slots[[o.id for o in b.pool.options].index(b.positive)] += 1
            for it in (a,c):
                ids = next(iter(it.proofs))
                self.assertTrue(ids <= set(it.case.texts()))
                self.assertTrue(matches(it,dict(answer(f.answers[0]),citations=list(ids))))
                self.assertFalse(matches(it,dict(answer(f.answers[0]),citations=[])))
        self.assertEqual(set(slots.values()), {2})

    def test_routes(self):
        it = panel()[1]
        routes = [(draft(abstain(),"open"),"seal"),(draft(abstain(),"open",True),"full"),
                  (draft(abstain()),"full"), (draft(answer()),"local"),
                  (dict(draft(answer()),result_type="year"),"full")]
        for data,want in routes:
            self.assertEqual(candidate.inspect_draft(candidate.Draft.model_validate(data),it.case)[0],want)
        data = draft(answer())
        data["rows"][0]["parents"]=[0]
        with self.assertRaisesRegex(ValueError,"upstream"):
            candidate.inspect_draft(candidate.Draft.model_validate(data),it.case)

    def test_budget_cannot_spend_past_cap(self):
        with TemporaryDirectory() as t:
            wire = FixtureWire()
            with self.assertRaisesRegex(RuntimeError, "budget"):
                asyncio.run(study.execute(panel(),"fixture",Path(t),Decimal(".001"),wire))
            self.assertEqual(wire.calls, [])
            self.assertEqual(study.budget(Path(t)/"budget.sqlite3"), (0,0))

    def test_missing_usage_keeps_reservation(self):
        class NoUsage:
            async def stream(self, config, body):
                yield {"choices": [{"delta": {"content":"{}"}, "finish_reason":"stop"}]}
        with TemporaryDirectory() as t:
            with self.assertRaisesRegex(RuntimeError, "usage"):
                asyncio.run(study.execute(panel(),"fixture",Path(t),Decimal("2"),NoUsage()))
            self.assertEqual(study.budget(Path(t)/"budget.sqlite3")[1],1)
            with self.assertRaisesRegex(RuntimeError, "Outstanding reservation"):
                asyncio.run(study.execute(panel(),"fixture",Path(t),Decimal("2"),NoUsage()))

    def test_error_and_recovery(self):
        it=panel()[1]
        for wire,routes,error in [(FixtureWire(audit="need_context"),["local","full"],False),
                                  (FixtureWire(malformed=True),["local"],True),
                                  (FixtureWire(reader=draft(abstain(),"open")),["seal"],False)]:
            with TemporaryDirectory() as t:
                row=asyncio.run(study.run_item(it,"compact",Path(t),wire))
                self.assertEqual(row["trace"]["routes"],routes)
                self.assertEqual("diagnosis" in row["errors"],error)
                self.assertEqual("repair" in row,not error)
                if error:
                    self.assertNotIn("selection",row)
                    self.assertEqual(row["usage"]["diagnosis"]["requests"],2)

    def test_all_arms_blind_scoring_and_resume(self):
        with TemporaryDirectory() as t:
            directory=Path(t); items=panel(); wire=FixtureWire()
            result=asyncio.run(study.execute(items,"fixture",directory,Decimal("2"),wire))
            calls=len(wire.calls)
            self.assertGreater(calls,144)
            for arm in ARMS:
                self.assertEqual(result["arms"][arm]["diagnosis_errors"],0)
                self.assertEqual(result["arms"][arm]["repair_no_result"],0)
            again=asyncio.run(study.execute(items,"fixture",directory,Decimal("2"),wire))
            self.assertEqual(result,again)
            self.assertEqual(calls,len(wire.calls))
            self.assertEqual(result["outstanding"],0)
            rows={(a,it.case.case_id):json.loads((directory/a/it.case.case_id/"result.json").read_text())
                  for it in items for a in ARMS}
            jobs,mapping=blind_reviews(items,rows,"fixture")
            ratings=directory/"ratings.jsonl"
            ratings.write_text("")
            with self.assertRaisesRegex(ValueError,"Incomplete"):
                score_reviews(items,rows,jobs,mapping,ratings)
            lines=[]
            for alias,job in jobs.items():
                suff=job["reference"]["expected_action"]=="ANSWER"
                lines.append(json.dumps({"alias":alias,"rating": dict(decision_correct=suff,
                    answer_correct=False if suff else None,answer_supported=False,gap_coverage="not_applicable",
                    extra_gap_requests=None,justification="Fixture.")}))
            ratings.write_text("\n".join(lines))
            semantic=score_reviews(items,rows,jobs,mapping,ratings)
            self.assertEqual(semantic["compact"]["unsupported_all"],32)
            decision=development_decision(semantic,result["arms"])
            self.assertFalse(decision["advance_to_fresh_validation"])
            self.assertFalse(decision["checks"]["extra_cost_vs_structured_justified"])
