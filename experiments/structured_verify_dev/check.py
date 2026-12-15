"""No-network controls for actual prompt identity, neutral treatment, skips, errors and accounting."""
import json
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import run
from verify_results import audit
from src.contracts import canonical, digest
from src.storage import Ledger
from src.pipeline import Runner


class Fixture:
    def __init__(self, items):
        self.labels={canonical(c.visible()):(i,g,c) for i,g,c,_ in items}
        self.orders=[]
        self.review_prompts={}

    async def stream(self, cfg, body):
        instruction=body["messages"][0]["content"]
        payload=json.loads(body["messages"][1]["content"])
        q=payload["question"]
        if "List sufficient proof paths" in instruction:
            result={"paths":[{"root":"r","nodes":[{"id":"r","kind":"LOOKUP","claim":"Required fact"}]}]}
        elif "Ground each LOOKUP" in instruction:
            result={"links":[]}
        else:
            draft=payload.pop("draft",None)
            i,g,c=self.labels[canonical(payload)]
            if draft is not None:
                arm="C" if "challenge each proposed gap" in instruction else "B"
                self.orders.append((cfg.model,c.case_id,arm,digest(draft)))
                self.review_prompts[arm]=instruction
            aid=c.sentences[0].id
            given=dict(decision="ANSWER",answer=run.FAMILIES[i].aliases[0],citations=[s.id for s in c.sentences],
                       gaps=[],gap_detail=None,explanation="Fixture answer")
            abstain=dict(decision="ABSTAIN",answer=None,citations=[],gaps=["Required relation"],
                         gap_detail=dict(known_facts=[],missing_relation="Required relation",evidence_needed="Direct support"),
                         explanation="Fixture missing fact")
            if "flat checklist" in instruction:
                # One pair produces an invalid first call and an initial abstention;
                # the other pair always answers and triggers both neutral and Verify.
                diag=abstain if i==1 else given
                result=dict(requirements=[dict(claim="Target",status="SUPPORTED",citations=[aid])],diagnosis=diag)
                if i==1 and g: result["requirements"]=[]
            else:
                result=abstain if draft is not None and not g and arm=="C" else given
        yield {"model":cfg.model,"system_fingerprint":"fixture", "choices":[
               {"delta":{"content":canonical(result)},"finish_reason":"stop"}],
               "usage":{"prompt_tokens":10,"completion_tokens":8,"total_tokens":18}}


class Checks(unittest.IsolatedAsyncioTestCase):
    async def test_original_verify_identity(self):
        item=run.panel()[0]; capture=[]
        class Spy:
            config=run.MODELS["pro"]; calls=[]
            async def ask(self,stage,instruction,payload):
                capture.append((stage,instruction,payload))
                return dict(decision="ANSWER",answer="x",gaps=[],citations=[item[2].sentences[0].id],explanation="x")
        with TemporaryDirectory() as tmp:
            spy=Spy();spy.ledger=Ledger(Path(tmp))
            await Runner(spy).run(item[2],"identify_verify")
            draft=spy.ledger.read("stage2_reader",reader_key(spy.ledger))["data"]["draft"]
            await run.typed(spy,"verify",run.PROMPTS["C"],{**item[2].visible(),"draft":draft},run.Diagnosis)
            self.assertEqual(capture[1],capture[2])
            self.assertEqual(run.PROMPTS["B"].split(". ",1)[1],run.PROMPTS["C"].split(". ",1)[1])

    async def test_complete_schedule(self):
        items=run.preflight(); key=run.identity()
        with TemporaryDirectory() as tmp:
            out=Path(tmp)/"scripted"
            report=await run.execute(out,key,items,Decimal("2"),Fixture(items))
            acceptance=audit(out,key,items,run.MODELS,run.ROUNDS)
            self.assertEqual((acceptance["verified_outcomes"],acceptance["unique_reviews"],
                              acceptance["initial_errors"]),(576,264,6))
            self.assertEqual(len(report["by_round"]),24)
            self.assertEqual(report["groups"]["pro/C"]["fixed_false_answer"],33)
            self.assertTrue(report["pro_minus_flash_for_C_minus_B"])
            self.assertTrue(all(v["mean"]==0 for v in report["pro_minus_flash_for_C_minus_B"].values()))

    async def test_all_models_rounds_budget_resume_and_errors(self):
        items=run.preflight()[:4]
        fixture=Fixture(items)
        with TemporaryDirectory() as tmp:
            out=Path(tmp)/"fixture"
            with self.assertRaisesRegex(RuntimeError,"budget cannot cover"):
                await run.execute(out,"fixture",items,Decimal("0.000001"),fixture)
            self.assertFalse(list(out.rglob("*.pending")))
            report=await run.execute(out,"fixture",items,Decimal("2"),fixture)
            checked=audit(out,"fixture",items,run.MODELS,run.ROUNDS)
            self.assertEqual((checked["unique_reviews"],checked["initial_errors"],checked["verified_outcomes"]),(24,6,96))
            for m in run.MODELS:
                self.assertEqual(report["groups"][m+"/C"]["fixed_false_answer"],3)
                self.assertEqual(report["groups"][m+"/B"]["fixed_false_answer"],0)
                self.assertEqual(report["groups"][m+"/C"]["error"],3)
                self.assertEqual(report["groups"][m+"/cost"]["calls"]-report["groups"][m+"/cost"]["physical_calls"],6)
            n=len(fixture.orders)
            saved=await run.execute(out,"fixture",items,Decimal("2"),fixture)
            self.assertEqual(report,saved)
            self.assertEqual(n,len(fixture.orders))
            for i in range(0,n,2):
                a,b=fixture.orders[i:i+2]
                self.assertEqual((a[0],a[1],a[3]),(b[0],b[1],b[3]))
                self.assertNotEqual(a[2],b[2])
            self.assertEqual({v[2] for v in fixture.orders[::2]},{"B","C"})
            self.assertFalse(any(k in j for j in map(json.loads,(out/"blind_review.jsonl").read_text().splitlines())
                                 for k in ("rep","arm","model","family")))


def reader_key(ledger):
    import sqlite3
    with sqlite3.connect(ledger.db) as db:
        return db.execute("SELECT key FROM stage WHERE name='stage2_reader'").fetchone()[0]


if __name__=="__main__":
    unittest.main()
