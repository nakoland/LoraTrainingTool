"""Summarize balanced pairs of ordinary and DOP steps, retaining slow steps."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def signature(row):
    return tuple(row[k] for k in ("step", "width", "height", "caption", "dop"))


def summarize(path, rows, reference, warmup):
    for i, row in enumerate(rows, 1):
        if int(row["step"]) != i or not math.isfinite(float(row["loss"])):
            raise ValueError((path, i))
    sample = rows[warmup:]
    times = [float(x["seconds"]) for x in sample]
    n_dop = sum(int(x["dop"]) for x in sample)
    matched = len(rows) == len(reference) and all(signature(x) == signature(y) for x, y in zip(rows, reference))
    usable = matched and times and len(times) == n_dop * 2
    result = dict(case=path.stem, steps=len(rows), buckets=len({(x["width"], x["height"]) for x in rows}),
                  measured=len(sample), dop=n_dop, matched=matched)
    if times:
        result.update(mean_s=round(mean(times), 5), median_s=round(median(times), 5),
                      p95_s=sorted(times)[math.ceil(len(times)*.95)-1], max_s=max(times))
        for d in (0, 1):
            subset = [float(x["seconds"]) for x in sample if int(x["dop"]) == d]
            if subset:
                result[f"dop{d}_s"] = round(mean(subset), 5)
    for field in ("alloc_MiB", "reserved_MiB", "dedicated_MiB", "shared_MiB", "inactive_MiB", "free_MiB", "retries"):
        values = [float(x[field]) for x in rows if x.get(field)]
        if values:
            result[field] = (min if field == "free_MiB" else max)(values)
    if usable:
        base = mean(float(x["seconds"]) for x in reference[warmup:])
        result["reduction_pct"] = round(100*(1-mean(times)/base), 2)
        result["loss_mae"] = mean(abs(float(x["loss"])-float(y["loss"])) for x,y in zip(sample, reference[warmup:]))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    base = read(opts.inputs[0])
    results = [summarize(p, read(p), base, opts.warmup) for p in opts.inputs]
    for row in results:
        print(" ".join(f"{k}={v}" for k,v in row.items()))
    if opts.output:
        keys = list(dict.fromkeys(k for row in results for k in row))
        with opts.output.open("w", encoding="utf8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(results)


if __name__ == "__main__":
    main()
