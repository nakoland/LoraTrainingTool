# 실험 결과 그림 모아 보기 (로컬 HTML). 실행: python -X utf8 make_gallery.py → gallery.html
import collections
import html
import json
import os

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.join(HERE, "campaign", "eval")
GAL = os.path.join(HERE, "campaign", "gallery")
os.makedirs(GAL, exist_ok=True)


def sheet(folder, out, n_max=48, w=130):
    """쌍 폴더의 N / Na 를 나란히 작은 그림으로."""
    names = sorted({f[:-4] for f in os.listdir(folder) if f.endswith(".png") and not f.endswith("_mask.png") and not f[:-4].endswith("a")},
                   key=lambda s: int(s) if s.isdigit() else 0)[:n_max]
    tiles = []
    for n in names:
        a, b = os.path.join(folder, f"{n}.png"), os.path.join(folder, f"{n}a.png")
        if not os.path.exists(b):
            continue
        A, B = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
        h = round(A.height * w / A.width)
        t = Image.new("RGB", (w * 2 + 2, h), "black")
        t.paste(A.resize((w, h)), (0, 0)); t.paste(B.resize((w, h)), (w + 2, 0))
        tiles.append(t)
    if not tiles:
        return None
    cols = 8
    tw, th = tiles[0].size
    s = Image.new("RGB", (cols * (tw + 5), ((len(tiles) + cols - 1) // cols) * (th + 5)), (60, 60, 60))
    for k, t in enumerate(tiles):
        s.paste(t, ((k % cols) * (tw + 5), (k // cols) * (th + 5)))
    s.save(out, quality=88)
    return out


def metrics():
    m = os.path.join(EVAL, "metrics.jsonl")
    seen = {}
    for line in open(m, encoding="utf-8"):
        r = json.loads(line)
        seen[(r["lora"], r["weight"], r["prompt"], r["seed"])] = r
    agg = collections.defaultdict(list)
    for (lora, w, _p, _s), r in seen.items():
        agg[(lora, w)].append(r)
    out = collections.defaultdict(dict)
    for (lora, w), rs in agg.items():
        n = len(rs)
        out[lora][w] = (sum(r["gap"] - r["gap_base"] for r in rs) / n, sum(r["haze"] - r["haze_base"] for r in rs) / n,
                        sum(r["upper"] for r in rs) / n)
    return out


def rel(p):
    return os.path.relpath(p, HERE).replace("\\", "/")


def main():
    q = json.load(open(os.path.join(HERE, "queue.json"), encoding="utf-8"))
    M = metrics()
    grids = sorted(f for f in os.listdir(EVAL) if f.endswith("_grid.png"))
    parts = []
    parts.append("<h1>thigh gap 슬라이더 실험 결과 (2026-11-09)</h1>")
    parts.append("<p class=note>격자: 줄 = 프롬프트 3개 × 시드 2개, 칸 = 원본 · 배율 1 · 1.5 · 2 (높은 배율 평가는 3 · 4 · 6 별도 그림). "
                 "지표는 원본 대비 평균: 간격 = 아래 40% 다리 사이 배경 증가(%p), 번짐 = 아래 절반 옅게 바랜 픽셀 증가(%p), 위쪽 = 위 45% 픽셀 변화. "
                 "사용자 판단: 생성 쌍(pair_gen3·gen4)은 단순 spread legs 이고 상·하반신이 따로 노는 합성이라 잘못된 자료, tg5·tg7 은 쓸모없음.</p>")
    # 0. 첫 노이즈 원인 실험
    out = os.path.join(HERE, "out")
    first = [f for f in sorted(os.listdir(out)) if f.startswith("grid_")] if os.path.isdir(out) else []
    if first:
        parts.append("<h2>0. 5차 LoRA(gap2) 노이즈 원인 실험</h2><p class=note>칸: 원본 · 배율2 전체 · 뒤 블록 끔 · 배율3 σ≥0.6 · 배율2 σ≥0.8 · 배율3 σ≥0.8 · 배율3 σ≥0.9 · 배율3 σ≥0.8+뒤 블록 끔</p>")
        parts += [f"<img loading=lazy src='{rel(os.path.join(out, f))}'>" for f in first]
    # 자료
    parts.append("<h2>자료 쌍</h2>")
    for label, folder in [("사용자 원래 쌍 16개 (slider/pair, 합성 전)", "D:/AI/training/source/thigh_gap/slider/pair"),
                          ("생성 쌍 gen3 32개 (잘못된 자료: spread legs)", "D:/AI/training/source/thigh_gap/slider/pair_gen3"),
                          ("생성 쌍 gen4 48개 (잘못된 자료: 평행 프롬프트였지만 spread legs, 상·하반신 따로 놂)", "D:/AI/training/source/thigh_gap/slider/pair_gen4")]:
        if os.path.isdir(folder):
            p = sheet(folder, os.path.join(GAL, os.path.basename(folder) + ".jpg"))
            if p:
                parts.append(f"<h3>{html.escape(label)}</h3><img loading=lazy src='{rel(p)}'>")
    # 실험별
    order = [it for it in q if it.get("status") == "done" or it.get("eval_only")]
    used = set()
    for it in order:
        name = it["name"]
        if name.startswith("gen_"):
            continue
        prefix = name if not it.get("eval_only") else None
        gs = [g for g in grids if prefix and g.startswith(prefix + "-")] if prefix else [g for g in grids if any(os.path.basename(f).replace(".safetensors", "") + "_grid.png" == g for f in it["files"])]
        if name == "tg4_x05_hiw":
            gs = []
        if not gs and name != "tg4_x05_hiw":
            continue
        used.update(gs)
        ch = it.get("changes", {})
        parts.append(f"<h2>{html.escape(name)}</h2><p class=note>{html.escape(it.get('note', ''))}<br><code>{html.escape(json.dumps(ch, ensure_ascii=False))}</code></p>")
        for g in sorted(gs, key=lambda s: (len(s), s)):
            lora = g[:-len("_grid.png")]
            rows = "".join(f"<tr><td>{w:g}</td><td>{v[0]:.2f}</td><td>{v[1]:.2f}</td><td>{v[2]:.1f}</td></tr>" for w, v in sorted(M.get(lora, {}).items()))
            parts.append(f"<div class=ck><h3>{html.escape(lora)}</h3><table><tr><th>배율</th><th>간격</th><th>번짐</th><th>위쪽</th></tr>{rows}</table>"
                         f"<img loading=lazy src='{rel(os.path.join(EVAL, g))}'></div>")
    rest = [g for g in grids if g not in used]
    if rest:
        parts.append("<h2>기타</h2>")
        parts += [f"<div class=ck><h3>{html.escape(g)}</h3><img loading=lazy src='{rel(os.path.join(EVAL, g))}'></div>" for g in rest]
    hiw = os.path.join(HERE, "hiw60.png")
    if os.path.exists(hiw):
        parts.append(f"<h2>tg4_x05 60스텝을 배율 3·4·6 으로</h2><img loading=lazy src='{rel(hiw)}'>")
    css = ("body{background:#1b1b1b;color:#ddd;font:14px 'Malgun Gothic',sans-serif;margin:16px}h2{border-top:1px solid #444;padding-top:14px;margin-top:28px}"
           "img{max-width:100%;display:block;margin:6px 0}.note{color:#aaa}code{color:#9cf;font-size:12px}table{border-collapse:collapse;margin:4px 0}"
           "td,th{border:1px solid #444;padding:2px 8px;text-align:right}.ck{display:inline-block;vertical-align:top;width:460px;margin:0 10px 14px 0}")
    doc = f"<!doctype html><html lang=ko><meta charset=utf-8><title>thigh gap 실험 결과</title><style>{css}</style><body>{''.join(parts)}</body></html>"
    with open(os.path.join(HERE, "gallery.html"), "w", encoding="utf-8") as fh:
        fh.write(doc)
    print(os.path.join(HERE, "gallery.html"))


if __name__ == "__main__":
    main()
