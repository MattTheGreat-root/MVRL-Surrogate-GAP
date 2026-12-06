"""Fetch the pinned daily French industry portfolios and risk factors."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def inspect_archive(data, expected_columns):
    with ZipFile(io.BytesIO(data)) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"Expected one CSV, found {members}")
        with archive.open(members[0]) as stream:
            rows = csv.reader(io.TextIOWrapper(stream, encoding="latin-1"))
            first = last = ""
            count = 0
            for row in rows:
                date = row[0].strip() if row else ""
                if len(date) != 8 or not date.isdigit():
                    if count:
                        break
                    continue
                if len(row) != expected_columns + 1 or date <= last:
                    raise ValueError(f"Unexpected columns or date order at {date}")
                if not count:
                    first = date
                count += 1
                last = date
    if not count:
        raise ValueError("The first daily return table is empty")
    return {"first": first, "last": last, "trading_days": count}


def fetch(snapshot, output):
    output.mkdir(parents=True, exist_ok=True)
    for name, spec in snapshot.items():
        path = output / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(spec["url"], timeout=90) as response:
                data = response.read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != spec["sha256"]:
            raise ValueError(f"{name}: expected {spec['sha256']}, received {digest}. "
                             "Use the archived vintage or record a new snapshot separately.")
        coverage = inspect_archive(data, spec["columns"])
        if coverage != spec["coverage"]:
            raise ValueError(f"{name}: coverage differs from the snapshot")
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=output, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(path)
        print(f"{path.name}  {coverage['first']}–{coverage['last']}  {coverage['trading_days']} trading days")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "public")
    args = parser.parse_args()
    fetch(json.loads((ROOT / "public_snapshot.json").read_text()), args.output)
