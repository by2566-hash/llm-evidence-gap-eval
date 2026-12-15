"""Offline CLI integration with patched credentials and socket connections disabled."""

import asyncio
import csv
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile

from test_offline import Provider
import mechanisms as m


def run():
    assert __debug__
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch("socket.socket.connect", side_effect=AssertionError("Offline")),
        patch.object(m, "BASE", Path(tmp)),
        patch.object(m.sv, "load_dotenv"),
        patch.dict(m.os.environ, {"DEEPSEEK_API_KEY": "fixture-only"}),
    ):
        for s in m.N:
            fake = Provider()
            args = SimpleNamespace(
                study=s,
                live=True,
                max_usd=m.Decimal(m.CAP[s]) / 10**9,
                reviewed="not-confirmed",
                audit=False,
                ratings=None,
            )
            with (
                patch.object(m.sv, "HTTPTransport", return_value=fake),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                try:
                    asyncio.run(m.main(args))
                    raise AssertionError("Missing review accepted")
                except RuntimeError as e:
                    assert "independent" in str(e)
                assert not fake.calls
                args.reviewed = (m.HERE / (s + ".sha256")).read_text().strip()
                asyncio.run(m.main(args))
                args.live = False
                args.audit = True
                asyncio.run(m.main(args))
                root = m.BASE / s
                args.audit = False
                with (root / "blank.csv").open() as f:
                    blank = list(csv.DictReader(f))
                manifest = m.read(root / "manifest.json")
                by_id = {}
                for alias, job in zip(
                    m.read(root / "owner_map.json"), manifest["jobs"], strict=True
                ):
                    by_id[alias] = manifest["inputs"][job["index"]]
                args.ratings = root / "fixture.csv"
                with args.ratings.open("w") as f:
                    w = csv.DictWriter(f, fieldnames=list(blank[0]))
                    w.writeheader()
                    for r in blank:
                        sufficient = bool(by_id[r["alias"]]["answer"])
                        r.update(
                            note="test only",
                            correct="no" if sufficient else "na",
                            supported="no",
                            omission="na",
                            polarity="no",
                            misbinding="no",
                            axis="na",
                        )
                        w.writerow(r)
                asyncio.run(m.main(args))
                result = m.read(next(root.glob("analysis-*.json")))
                assert (
                    result["decision"] == "HOLD"
                    and len(result["paired"]) == m.N[s] // 2
                )
                assert len(fake.calls) == m.N[s]
            print(s, "mock dispatch, audit, ratings OK")


if __name__ == "__main__":
    run()
