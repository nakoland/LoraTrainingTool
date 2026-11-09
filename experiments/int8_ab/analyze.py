# run_exp.py 결과 분석: 스텝 속도·loss (TensorBoard), 생성 이미지 차이(PSNR), 비교 그리드 이미지
# 실행: venv\Scripts\python.exe -X utf8 my_moss\experiments\int8_ab\analyze.py

import glob
import os
import re
import statistics
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8")
E = os.path.dirname(os.path.abspath(__file__))
RUNS = ["A_bf16_s42", "B_int8_s42", "C_bf16_s1234"]
WARMUP = 30  # INT8 Triton autotune 이 끝나기 전 스텝 제외
# bf16 원본에 LoRA 를 합치면 ΔW 대부분이 bf16 반올림에 사라진다(원소 81~96% 불변) → 공정한 비교는 int8 합성 경로
COLS_INT8 = [("none_int8", "LoRA 없음"), ("A_int8", "A: bf16 학습"), ("B_int8", "B: int8 학습"), ("C_int8", "C: bf16 시드 다름")]
COLS_BF16 = [("none_bf16", "LoRA 없음"), ("A_bf16", "A: bf16 학습"), ("B_bf16", "B: int8 학습"), ("C_bf16", "C: bf16 시드 다름")]
GEN_NAMES = ["none_bf16", "A_bf16", "B_bf16", "C_bf16", "none_int8", "A_int8", "B_int8", "C_int8"]


def scalars(run):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    d = glob.glob(os.path.join(E, "logs", run, "**", "events.out.tfevents*"), recursive=True)
    if not d:
        return None
    ea = EventAccumulator(os.path.dirname(d[0]), size_guidance={"scalars": 0})
    ea.Reload()
    return {t: [(e.step, e.value, e.wall_time) for e in ea.Scalars(t)] for t in ea.Tags()["scalars"]}


def train_report():
    print("## 학습 속도·loss")
    data = {r: scalars(r) for r in RUNS}
    for r, sc in data.items():
        if not sc:
            print(f"{r}: 로그 없음")
            continue
        cur = sc["loss/current"]
        dts = [b[2] - a[2] for a, b in zip(cur, cur[1:]) if b[0] > WARMUP]
        first = [b[2] - a[2] for a, b in zip(cur, cur[1:]) if b[0] <= WARMUP]
        ep = [round(v, 5) for _, v, _ in sc.get("loss/epoch_average", [])]
        print(f"{r}: steps={cur[-1][0]}  s/step 중앙값={statistics.median(dts):.3f}  평균={statistics.mean(dts):.3f}  "
              f"(처음 {WARMUP}스텝 평균 {statistics.mean(first):.3f})  에포크 평균 loss={ep}")
    a, b, c = (data[r]["loss/current"] if data[r] else None for r in RUNS)
    if a and b:
        n = min(len(a), len(b), len(c) if c else 10**9)
        la, lb = np.array([x[1] for x in a[:n]]), np.array([x[1] for x in b[:n]])
        print(f"스텝별 loss 상관 A~B: {np.corrcoef(la, lb)[0, 1]:.4f}  평균 |차| {np.mean(np.abs(la - lb)):.5f}  상대 {np.mean(np.abs(la - lb) / la) * 100:.2f}%")
        if c:
            lc = np.array([x[1] for x in c[:n]])
            print(f"스텝별 loss 상관 A~C: {np.corrcoef(la, lc)[0, 1]:.4f}  평균 |차| {np.mean(np.abs(la - lc)):.5f}")
    return data


def load_gen(name):
    out = {}
    for p in glob.glob(os.path.join(E, "gen", name, "*.png")):
        m = re.search(r"_(\d{4})\.png$", os.path.basename(p))
        if m:
            out[int(m.group(1))] = p
    return out


def psnr(p1, p2):
    a = np.asarray(Image.open(p1).convert("L"), dtype=np.float64)
    b = np.asarray(Image.open(p2).convert("L"), dtype=np.float64)
    mse = np.mean((a - b) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def image_report():
    print("\n## 생성 이미지 차이 (같은 프롬프트·시드, 회색조 PSNR dB — 높을수록 비슷)")
    gens = {name: load_gen(name) for name in GEN_NAMES}
    pairs = [
        ("A_int8", "B_int8", "bf16 학습 vs int8 학습 (int8 합성 경로)  ← 핵심"),
        ("A_int8", "C_int8", "bf16 학습 시드 42 vs 1234 (int8 합성 경로)  ← 학습 흔들림 기준선"),
        ("A_int8", "none_int8", "LoRA 적용 vs 미적용 (int8 합성 경로)  ← LoRA 효과 크기"),
        ("A_bf16", "B_bf16", "bf16 학습 vs int8 학습 (bf16 합성 — LoRA 약화됨)"),
        ("A_bf16", "C_bf16", "bf16 학습 시드 42 vs 1234 (bf16 합성 — LoRA 약화됨)"),
        ("B_int8", "B_bf16", "int8 학습 LoRA: int8 원본 vs bf16 원본"),
        ("A_int8", "A_bf16", "bf16 학습 LoRA: int8 원본 vs bf16 원본"),
        ("none_int8", "none_bf16", "원본만: int8 vs bf16"),
    ]
    res = {}
    for x, y, label in pairs:
        seeds = sorted(set(gens[x]) & set(gens[y]))
        if not seeds:
            continue
        vals = [psnr(gens[x][s], gens[y][s]) for s in seeds]
        res[(x, y)] = vals
        print(f"{x:>9} vs {y:<9} 평균 {np.mean(vals):5.2f}  [{', '.join(f'{v:.1f}' for v in vals)}]  {label}")
    return gens, res


def grid(gens, COLS, filename):
    seeds = sorted(set().union(*[set(g) for g in gens.values()]))
    if not seeds:
        return
    T, H = 300, 34
    font = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 18)
    small = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 15)
    lw = 120
    img = Image.new("RGB", (lw + T * len(COLS), H + T * len(seeds)), (24, 24, 22))
    d = ImageDraw.Draw(img)
    for j, (_, label) in enumerate(COLS):
        d.text((lw + j * T + 8, 7), label, fill=(240, 239, 236), font=font)
    names = {1001: "마유미 교복", 1002: "마유미 교복", 1003: "마유미 도복", 1004: "마유미 도복",
             1005: "쿠미 교복", 1006: "쿠미 교복", 1007: "쿠미 도복", 1008: "쿠미 도복"}
    for i, s in enumerate(seeds):
        d.text((8, H + i * T + 8), f"{names.get(s, '')}\nseed {s}", fill=(195, 194, 183), font=small)
        for j, (name, _) in enumerate(COLS):
            p = gens.get(name, {}).get(s)
            if p:
                im = Image.open(p).convert("RGB")
                im.thumbnail((T - 4, T - 4), Image.LANCZOS)
                img.paste(im, (lw + j * T + 2, H + i * T + 2))
    path = os.path.join(E, filename)
    img.save(path)
    print(f"\n그리드: {path}")


def lora_delta(path):
    """모듈별 ΔW = alpha/rank * up @ down."""
    import torch
    from safetensors.torch import load_file

    sd = load_file(path)
    out = {}
    for k in sd:
        if k.endswith(".lora_down.weight"):
            m = k[: -len(".lora_down.weight")]
            down, up = sd[k].float(), sd[m + ".lora_up.weight"].float()
            alpha = float(sd.get(m + ".alpha", torch.tensor(down.shape[0])))
            out[m] = (up @ down) * (alpha / down.shape[0])
    return out


def weight_report():
    print("\n## LoRA 가중치 변화량 ΔW 비교 (모듈별 코사인 유사도 / 상대 차이)")
    import torch

    paths = {r: os.path.join(E, "out", r + ".safetensors") for r in RUNS}
    if not all(os.path.exists(p) for p in paths.values()):
        print("LoRA 파일 없음")
        return
    d = {r: lora_delta(p) for r, p in paths.items()}
    a, b, c = (d[r] for r in RUNS)
    for x, y, label in [(a, b, "A~B (bf16 vs int8, 같은 시드)"), (a, c, "A~C (bf16, 시드만 다름)")]:
        cos, rel = [], []
        for m in a:
            u, v = x[m].flatten(), y[m].flatten()
            cos.append(torch.nn.functional.cosine_similarity(u, v, dim=0).item())
            rel.append(((u - v).norm() / u.norm()).item())
        print(f"{label}: 코사인 평균 {np.mean(cos):.3f} (최저 {np.min(cos):.3f})  상대 차이 평균 {np.mean(rel):.3f}  모듈 {len(cos)}개")
    na = np.mean([a[m].norm().item() for m in a])
    nb = np.mean([b[m].norm().item() for m in b])
    nc = np.mean([c[m].norm().item() for m in c])
    print(f"ΔW 크기(모듈 평균 노름): A {na:.4f}  B {nb:.4f}  C {nc:.4f}")


def main():
    train_report()
    weight_report()
    gens, _ = image_report()
    grid(gens, COLS_INT8, "compare_grid_int8_merge.png")
    grid(gens, COLS_BF16, "compare_grid_bf16_merge.png")


if __name__ == "__main__":
    main()
