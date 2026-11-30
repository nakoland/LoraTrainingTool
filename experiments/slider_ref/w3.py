# down 초기값 공유·변화, up 열 구조, 블록 간 방향 겹침
import json, os, sys, re, math
import torch
from safetensors import safe_open
torch.set_grad_enabled(False)
LD = "D:/AI/#shared/models/lora/moss/"
OD = "O:/Ai/training/tool/sd-scripts-moss/my_moss/output/"
REF = {"Breasts": "BreastsMoss-v2-join-T5T-T4bE", "Thighs2": "Thighs_SldierMoss2-held-remap15", "Abs": "Abs_SldierMoss-held400-noop3-wpA",
       "Hips": "Hips_SliderMoss-held", "Waist": "Waist_SldierMoss-held-dark-clean-x2", "Weight": "WeightMoss-W3-ema"}
OURS = {"tg_A-05": OD + "moss261110_thigh_gap-000005.safetensors", "fiz": LD + "moss261116_fiz.safetensors", "aitool": LD + "moss261116_aitool.safetensors", "gap2": LD + "moss261109_thigh_gap2.safetensors"}
dev = "cuda"
def load(path):
    out = {}
    with safe_open(path, "pt") as f:
        for k in f.keys():
            m = re.match(r"lora_unet_layers_(\d+)_proj_(q|k|v|o)\.lora_(up|down)\.weight$", k)
            if m: out[(int(m.group(1)), m.group(2), m.group(3))] = f.get_tensor(k).float().to(dev)
    return out
L = {n: load(LD + p + ".safetensors") for n, p in REF.items()}
L.update({n: load(p) for n, p in OURS.items()})
names = list(REF)
cos = lambda a, b: float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-12))
print("== down 끼리 코사인(모듈 평균) ==")
print("         " + " ".join(f"{n:>8s}" for n in names))
for a in names:
    row = []
    for b in names:
        xs = [cos(L[a][(blk, t, "down")], L[b][(blk, t, "down")]) for blk in range(0, 42, 3) for t in "qkvo"]
        row.append(sum(xs) / len(xs))
    print(f"{a:8s} " + " ".join(f"{x:8.4f}" for x in row))
print("== up 끼리 코사인(모듈 평균, 같은 rank 번호 기준) ==")
for a in names:
    row = []
    for b in names:
        xs = [cos(L[a][(blk, t, "up")], L[b][(blk, t, "up")]) for blk in range(0, 42, 3) for t in "qkvo"]
        row.append(sum(xs) / len(xs))
    print(f"{a:8s} " + " ".join(f"{x:8.4f}" for x in row))
# 공통 초기값 추정: 6개 평균 → 행 정규화가 얼마나 직교인가, 각 파일이 거기서 얼마나 벗어났나
print("== 추정 초기값(6개 평균) 기준 down 변화 ==")
for n in names:
    rel = []; inrow = []
    for blk in range(0, 42, 3):
        for t in "qkvo":
            D0 = sum(L[x][(blk, t, "down")] for x in names) / len(names)
            D = L[n][(blk, t, "down")]; dD = D - D0
            rel.append(float(dD.norm() / D0.norm()))
            # 변화가 초기 행공간 안(행끼리 섞기·크기 바꾸기)인지 밖인지
            Q, _ = torch.linalg.qr(D0.T)
            inrow.append(float((dD @ Q).norm() ** 2 / dD.norm() ** 2))
    print(f"{n:8s} |dD|/|D0| {sum(rel)/len(rel):.3f}  변화 중 초기 행공간 안 비율 {sum(inrow)/len(inrow):.3f}")
D0 = sum(L[x][(0, "q", "down")] for x in names) / len(names)
G = D0 @ D0.T
print("추정 D0 (blk0.q) 행 노름:", [round(float(x), 3) for x in G.diag().sqrt()][:8], " 행끼리 |cos| 평균:", float(((G / G.diag().sqrt()[:, None] / G.diag().sqrt()[None]) - torch.eye(16, device=dev)).abs().mean()))
# 같은 파일 안에서 모듈끼리 down 이 같은 초기값인가
h = L["Hips"]
print("Hips: cos(D blk0.q, blk1.q)", round(cos(h[(0, "q", "down")], h[(1, "q", "down")]), 4), " cos(D blk0.q, blk0.k)", round(cos(h[(0, "q", "down")], h[(0, "k", "down")]), 4), " cos(D blk0.q, blk0.o)", round(cos(h[(0, "q", "down")], h[(0, "o", "down")]), 4))
# up 열 노름: rank 번호별(평균) — join 구조·held 구조
print("== up 열 노름(모든 모듈 평균, rank 번호순) / down 행 노름 ==")
for n in list(REF) + list(OURS):
    r = L[n][(0, "q", "up")].shape[1]
    un = torch.stack([L[n][k].norm(dim=0) for k in L[n] if k[2] == "up"]).mean(0)
    dn = torch.stack([L[n][k].norm(dim=1) for k in L[n] if k[2] == "down"]).mean(0)
    print(f"{n:8s} U:", " ".join(f"{float(x):.3f}" for x in un), "| D:", " ".join(f"{float(x):.2f}" for x in dn))
# 한 모듈 안에서 up 열 노름의 쏠림(정렬해서 평균) — 낮은 유효 rank 가 열 단위인지
print("== 모듈마다 up 열 노름을 큰 순으로 정렬해 평균(가장 큰 것 = 1) ==")
for n in list(REF) + list(OURS):
    s = torch.stack([torch.sort(L[n][k].norm(dim=0), descending=True).values for k in L[n] if k[2] == "up"])
    s = (s / s[:, :1]).mean(0)
    print(f"{n:8s}", " ".join(f"{float(x):.2f}" for x in s))
