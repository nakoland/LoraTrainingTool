# eval_lora.py 의 metrics.jsonl 을 LoRA·배율별로 모아 표로 만든다 → campaign/summary.txt
# 간격 = 다리 사이 배경 증가(%p, 원본 대비), 번짐 = 옅게 바랜 픽셀 증가(%p), 위쪽 = 위 45% 평균 픽셀 변화(0~255)
# 점수(참고용) = 간격 − 1.5 × max(0, 번짐 − 0.3) − 0.05 × 위쪽.  판단은 격자 그림으로 한다.
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(HERE, "campaign", "eval", "metrics.jsonl")


def main():
    if not os.path.exists(M):
        return
    agg = collections.defaultdict(list)
    seen = {}
    for line in open(M, encoding="utf-8"):
        r = json.loads(line)
        seen[(r["lora"], r["weight"], r["prompt"], r["seed"])] = r  # 같은 그림을 다시 재면 마지막 값
    for (lora, w, _p, _s), r in seen.items():
        agg[(lora, w)].append(r)
    rows = []
    for (lora, w), rs in agg.items():
        gap = sum(r["gap"] - r["gap_base"] for r in rs) / len(rs)
        hz = sum(r["haze"] - r["haze_base"] for r in rs) / len(rs)
        up = sum(r["upper"] for r in rs) / len(rs)
        gmin = min(r["gap"] - r["gap_base"] for r in rs)
        score = gap - 1.5 * max(0.0, hz - 0.3) - 0.05 * up
        rows.append((lora, w, gap, gmin, hz, up, score, len(rs)))
    rows.sort(key=lambda x: (x[0], x[1]))
    lines = [f"{'LoRA':34s} {'배율':>4s} {'간격':>6s} {'최소':>6s} {'번짐':>6s} {'위쪽':>6s} {'점수':>6s}  n"]
    for r in rows:
        lines.append(f"{r[0]:34s} {r[1]:4g} {r[2]:6.2f} {r[3]:6.2f} {r[4]:6.2f} {r[5]:6.1f} {r[6]:6.2f}  {r[7]}")
    lines.append("")
    lines.append("점수 순 상위 15")
    for r in sorted(rows, key=lambda x: -x[6])[:15]:
        lines.append(f"{r[0]:34s} {r[1]:4g} 간격 {r[2]:5.2f} 번짐 {r[4]:5.2f} 위쪽 {r[5]:5.1f} 점수 {r[6]:5.2f}")
    text = "\n".join(lines)
    with open(os.path.join(HERE, "campaign", "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
