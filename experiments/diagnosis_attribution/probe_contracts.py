"""Change one supplied evidence/link/checklist property and run the real harness offline."""
import asyncio
import json
import sys
import tempfile
from pathlib import Path

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1]))
from src.contracts import BlindCase
from src.model import Config
from src.pipeline import Runner
from src.storage import Ledger


class ScriptedReplies:
    def __init__(self, directory, replies):
        self.config = Config(model="offline-scripted")
        self.ledger = Ledger(directory)
        self.calls = []
        self.replies = replies

    async def ask(self, stage, instruction, payload):
        self.calls.append(stage)
        return self.replies[stage]


async def main():
    case = BlindCase.model_validate({
        "case_id": "role-direction-control", "question": "Who is Mira's father?",
        "sentences": [{"id": "P1.S1", "text": "Ivo is Mira's father."},
                      {"id": "P2.S1", "text": "Ivo is Mira's grandfather."}],
    })
    # The two spans form deliberately separate alternatives. Each trial receives only its designated span.
    fact = {"claim": "Identity of Mira's father", "status": "SUPPORTED", "citations": ["P1.S1"]}
    unused = {"claim": "Mira's father's full date of birth", "status": "UNKNOWN", "citations": []}
    graph = {"root": "r", "nodes": [{"id": "r", "kind": "LOOKUP", "claim": fact["claim"]}]}
    log = []

    async def trial(name, method, index, expected, extra=False, quote_override=None, omit=False):
        span = case.sentences[index]
        visible = case.model_copy(update={"sentences": (span,)})
        diag = {"decision": "ANSWER", "answer": "Ivo", "gaps": [], "citations": [span.id],
                "explanation": "The candidate is Ivo.", "gap_detail": None}
        item = {**fact, "citations": [span.id]}
        edge = {"node": "r", "span": span.id, "quote": quote_override or span.text,
                "value": "Ivo", "verdict": "SUPPORTS"}
        replies = {"identify": diag, "verify": diag, "planner": {"paths": [graph]},
                   "link": {"links": [] if omit else [edge]},
                   "structured": {"requirements": [item, unused] if extra else [item], "diagnosis": diag}}
        with tempfile.TemporaryDirectory() as temp:
            model = ScriptedReplies(temp, replies)
            try:
                _, final = await Runner(model).run(visible, method)
                actual = final.decision
            except ValueError as e:
                actual = str(e)
            assert actual == expected, (name, method, actual, expected)
            log.append(dict(control=name, method=method, evidence=span.text, stages=model.calls, actual=actual))

    for method in ("structured", "identify_verify", "certify_fixed"):
        await trial("correct role", method, 0, "ANSWER")
        await trial("true quote with wrong role, model endorses", method, 1, "ANSWER")
    await trial("additional open item unrelated to target", "structured", 0, "open required checklist item", extra=True)
    await trial("wrong-role link withdrawn", "certify_fixed", 1, "ABSTAIN", omit=True)
    await trial("nonverbatim cited text", "certify_fixed", 0, "invalid leaf or ungrounded quotation",
                quote_override="Ivo is the father of Mira.")
    (OUT / "probe_results.json").write_text(json.dumps(log, indent=2) + "\n")
    print(f"{len(log)} asserted offline harness outcomes")


if __name__ == "__main__":
    asyncio.run(main())
