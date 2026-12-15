"""Fixed, local Dev inputs and target-edge annotations. No Test or Judge inputs."""
import json
from dataclasses import dataclass
from pathlib import Path

from src.closure import evaluate
from src.contracts import BlindCase, Graph, Link, Node, Path as Proof, Span, digest


@dataclass(frozen=True)
class Packet:
    name: str
    group: str
    case: BlindCase
    path: Proof
    target: int
    keep: bool
    historical_actions: tuple | None = None


def stage(folder, name):
    records = {}
    for line in (folder / (name + ".jsonl")).read_text().splitlines():
        row = json.loads(line)
        if digest([name, row["key"], row["data"]]) != row["sha256"]:
            raise ValueError(f"Damaged {name} snapshot")
        records[row["key"]] = row["data"]
    return records


def real_packets(root):
    cases = {c.case_id: c for c in (
        BlindCase.model_validate_json(line) for line in
        (root / "step2/preview/blind/cases.jsonl").read_text().splitlines()
    )}
    pro = "v4_pro_pilot/step2_9_verify"
    flash = "flash_pilot_01"
    rows = [
        ("archive-1", "language", pro, "5d04f8875bd9fa1477", "4d94d968e78bee2369ee1ce9891d514a9754c897157e22c9cfbda24756e0345b", "v1", False),
        ("archive-2", "language", pro, "61ec0e9b7b871ad493", "8f320a1d3001f5b0551a7ea7dd4edacb11148c65363d45ce97013dbe3df2d441", "v1", True),
        ("archive-3", "language", flash, "5d04f8875bd9fa1477", "23b72dba8469903c4a47ffac67370482bcaaa22b6643a73b09635b358247a130", "language_version_in_era", False),
        ("archive-4", "film", pro, "f7ba36cee70d3bb093", "db605d7cecc61aae71e10f8f1d3869c2b4662a99f1bee2d2ab15d8cde0cff570", "dir_birth_phalitamsha", True),
    ]
    for name, group, source, cid, rid, target_node, keep in rows:
        folder = root / "runs" / source
        walker = stage(folder, "stage3_walker")[rid]
        reader = stage(folder, "stage2_reader")[walker["reader_key"]]
        case = cases[cid]
        if reader["input"] != digest(case):
            raise ValueError("Reader input mismatch")
        raw_path, = reader["paths"]
        checked, = walker["checks"]
        path = Proof.model_validate(raw_path)
        target, = [i for i, e in enumerate(path.links) if e.node == target_node]
        yield Packet(name, group, case, path, target, keep, tuple(checked["actions"]))


def synthetic_packets():
    # In each pair the question, graph, value and link metadata stay fixed.
    # Only the selected sentence and its matching verbatim quotation change.
    families = [
        ("date", "When was Northlight commissioned?", "1988-05-04", (),
         "Northlight was commissioned on 4 May 1988.", "Northlight was inspected on 4 May 1988."),
        ("alias", "Who captained Northlight?", "Mara Vale",
         ("The crew register lists Mara Vale under the abbreviation M. Vale.",),
         "M. Vale captained Northlight.", "M. Vale inspected Northlight."),
        ("year", "How many specimens did the 2018 census count?", "84", (),
         "The 2018 census counted 84 specimens.", "The 2019 census counted 84 specimens."),
        ("entity", "Who supervised the Lake Annex?", "Reed", (),
         "Reed supervised the Lake Annex while Noa supervised the Hill Annex.",
         "Noa supervised the Lake Annex while Reed supervised the Hill Annex."),
    ]
    for group, question, value, context, positive, negative in families:
        for suffix, sentence, keep in [("a", positive, True), ("b", negative, False)]:
            name = group + "-" + suffix
            sentences = [Span(id=f"P{i}.S1", text=t) for i, t in enumerate((sentence, *context), 1)]
            case = BlindCase(case_id=name, question=question, sentences=sentences)
            graph = Graph(root="fact", nodes=[Node(id="fact", kind="LOOKUP", claim=question)])
            link = Link(node="fact", verdict="SUPPORTS", value=value, span="P1.S1", quote=sentence)
            path = Proof(event="path_ready", path_id="path1", version=1, graph=graph, links=[link])
            yield Packet(name, group, case, path, 0, keep)


def load_panel(root: Path):
    packets = list(real_packets(root)) + list(synthetic_packets())
    for p in packets:
        evaluate(p.case, p.path)
        if any(e.verdict != "SUPPORTS" for e in p.path.links):
            raise ValueError("This experiment covers proposed support links only")
    return packets
