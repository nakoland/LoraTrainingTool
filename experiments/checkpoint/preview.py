"""Build an offline view of the December 17 trials with no captions or prompts."""
import csv
import json
from pathlib import Path
from report import read, signature, summarize

ROOT = Path(__file__).resolve().parent
CASES = {
    "warm/int8-0": "INT8 · 기본",
    "warm/sac-0": "FA2 보관 · N=0",
    "sweep/int8-8": "INT8 · N=8",
    "epoch/sac-8": "FA2 보관 · N=8",
    "sweep/int8-10": "INT8 · N=10",
    "sweep/int8-12": "INT8 · N=12",
    "sweep/int8-14": "INT8 · N=14",
    "warm/gc-14": "캐시 회수 · N=14",
    "warm/async-14": "CPU 전송 · N=14",
    "sweep/bf16-0": "BF16 · 기본",
    "sweep/bf16-4": "BF16 · N=4",
}
FIELDS = "seconds width height alloc_MiB reserved_MiB dedicated_MiB shared_MiB free_MiB dop text_tokens".split()


def build():
    baseline = read(ROOT / "warm/int8-0.csv")
    assert len(baseline) == 100
    data, summary = [], []
    for key, label in CASES.items():
        path = ROOT / (key + ".csv")
        if not path.exists():
            continue
        rows = read(path)
        if not rows:
            continue
        prefix = rows[:100]
        for r, ref in zip(prefix, baseline):
            if signature(r) != signature(ref):
                raise ValueError(f"input sequence differs: {key} at {r['step']}")
        result = summarize(path, prefix, baseline, 20)
        result["source"] = key
        summary.append(result)
        data.append(dict(label=label, rows=[[float(r[k]) for k in FIELDS] for r in rows]))
    keys = list(dict.fromkeys(k for row in summary for k in row))
    with (ROOT / "summary.csv").open("w", newline="", encoding="utf8") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(summary)
    html = (ROOT / "viewer.template").read_text(encoding="utf8")
    (ROOT / "results.html").write_text(html.replace("@@DATA@@", json.dumps(data, ensure_ascii=False, separators=(",",":"))),
                                       encoding="utf8")


if __name__ == "__main__":
    build()
