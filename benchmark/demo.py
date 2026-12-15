"""Construct a fictional case family in a temporary directory. No inference."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .families import build_pool


def example():
    return {
        "source": "fictional", "id": "red-kite-demo", "group_keys": ["kite"],
        "question": "Which city hosted the winner of the kite contest?",
        "units": ["The kite contest winner was team Lark.",
                  "Team Lark visited the coast.",
                  "Team Lark was hosted by Rion.",
                  "Team Swan was hosted by Elda.",
                  "Team Wren was hosted by Daro.",
                  "Team Ibis was hosted by Pavo."],
        "pos": 2, "support": [0, 2], "answer": "Rion",
        "gap": "Which city hosted team Lark?",
    }


def main():
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        key, = build_pool([example()], out, "test")
        cases = [json.loads(row) for row in (out / "blind/cases.jsonl").read_text().splitlines()]
        pool, = map(json.loads, (out / "postseal/pools.jsonl").read_text().splitlines())
        assert len(cases) == 4 and pool["case_id"] == key["case_ids"]["incomplete"]
        assert len(pool["options"]) == 4
        by_id = {c["case_id"]: c for c in cases}
        for condition, cid in key["case_ids"].items():
            spans = [s["text"] for s in by_id[cid]["sentences"]]
            assert any("Rion" in s for s in spans) == (condition in {"complete", "repair-correct"})
            print(condition, " | ".join(spans))
        print("Pool for the incomplete view (revealed here for inspection only):")
        for item in pool["options"]:
            print(" ", item["text"])


if __name__ == "__main__":
    main()
