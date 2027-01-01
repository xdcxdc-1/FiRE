"""Check the published experiment metadata and LongBench summary without a GPU."""
import csv
import json
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(valid, message):
    if not valid:
        raise ValueError(message)


def main():
    pins = (ROOT / "requirements.txt").read_text().splitlines()
    with (ROOT / "longbench.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    expected = {(m, str(b)) for m in ("llama", "mistral") for b in (128, 256, 512)}
    for row in rows:
        model, budget = row["model"], row["budget"]
        check((model, budget) in expected, "Duplicate or unexpected run")
        expected.remove((model, budget))
        cfg = json.loads((ROOT / f"{model}.json").read_text())
        train, cal, bench = (cfg[k] for k in ("training", "calibration", "longbench"))
        check(train["probes"] == cal["protocol"]["T"] == 32, "Probe count mismatch")
        check(train["reference_epoch"] == 3 and train["epochs"] == 4, "Epoch mismatch")
        check(cal["protocol"]["B"] == 128, "Calibration budget mismatch")
        check(len(cal["features"]) == len(cal["weights"]) == 6, "Ranker mismatch")
        check(cal["weights"] == cal["fit"]["weights"], "Calibration fit mismatch")
        fit, dev = set(cal["train_samples"]), set(cal["dev_samples"])
        check(len(fit) == 37 and len(dev) == 10 and fit.isdisjoint(dev), "Calibration split")
        for package, version in bench["runtime"].items():
            check(f"{package}=={version}" in pins, f"Check {package} version")
        counts = bench["counts"]
        check(len(counts) == 16 and sum(counts.values()) == int(row["count"]) == 3750,
              "Unexpected evaluation size")
        avg = sum(Decimal(row[t]) for t in counts) / len(counts)
        check(abs(avg - Decimal(row["Avg16"])) <= Decimal("0.005"), "Avg16 mismatch")
        print(f"{model:8} B={budget}  Avg16={row['Avg16']}  OK")
    check(not expected, f"Missing runs: {expected}")


if __name__ == "__main__":
    main()
