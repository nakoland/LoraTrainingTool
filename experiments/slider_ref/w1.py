# 참고 슬라이더와 우리 슬라이더의 가중치 통계 (CPU)
import json, os, sys, re, math
import torch
from safetensors import safe_open
torch.set_grad_enabled(False)
LD = "D:/AI/#shared/models/lora/moss/"
OD = "O:/Ai/training/tool/sd-scripts-moss/my_moss/output/"
FILES = {
    "Breasts": LD + "BreastsMoss-v2-join-T5T-T4bE.safetensors",
    "Thighs2": LD + "Thighs_SldierMoss2-held-remap15.safetensors",
    "Abs": LD + "Abs_SldierMoss-held400-noop3-wpA.safetensors",
    "Hips": LD + "Hips_SliderMoss-held.safetensors",
    "Waist": LD + "Waist_SldierMoss-held-dark-clean-x2.safetensors",
    "Weight": LD + "WeightMoss-W3-ema.safetensors",
    "tg_A-05": LD.replace("lora/moss/", "lora/moss/") + "../../../../" if False else OD + "moss261110_thigh_gap-000005.safetensors",
    "gap2": LD + "moss261109_thigh_gap2.safetensors",
    "fiz": LD + "moss261116_fiz.safetensors",
    "fiz3": LD + "moss261116_fiz3.safetensors",
    "aitool": LD + "moss261116_aitool.safetensors",
    "4Rgap": LD + "moss261116_4Rgap.safetensors",
}
BASE = "D:/AI/#shared/models/diffusion_models/moss_image_base_bf16.safetensors"
TYPES = ["q", "k", "v", "o"]
dev = "cuda" if torch.cuda.is_available() and "--cpu" not in sys.argv else "cpu"

def load(path):
    out = {}
    with safe_open(path, "pt") as f:
        keys = list(f.keys())
        mods = sorted({k.rsplit(".", 2)[0] if k.endswith(".weight") else k.rsplit(".", 1)[0] for k in keys})
        for m in mods:
            U = f.get_tensor(m + ".lora_up.weight").float().to(dev)
            D = f.get_tensor(m + ".lora_down.weight").float().to(dev)
            a = float(f.get_tensor(m + ".alpha").float()) if m + ".alpha" in keys else D.shape[0]
            out[m] = (U, D, a / D.shape[0])
    return out

def fro2(U, D, s):  # ||s U D||_F^2
    return float(((U.T @ U) * (D @ D.T)).sum()) * s * s

def svals(U, D, s):
    Qu, Ru = torch.linalg.qr(U); Qd, Rd = torch.linalg.qr(D.T)
    return torch.linalg.svdvals(Ru @ Rd.T) * s

base = safe_open(BASE, "pt")
_bw = {}
def baseW(blk, t):
    if blk not in _bw:
        _bw.clear()
        qkv = base.get_tensor(f"layers.{blk}.proj.qkv.weight").float().to(dev)
        _bw[blk] = {"q": qkv[:3072], "k": qkv[3072:6144], "v": qkv[6144:], "o": base.get_tensor(f"layers.{blk}.proj.o.weight").float().to(dev)}
    return _bw[blk][t]

res = {}
for name, path in FILES.items():
    L = load(path)
    mods = {}
    other = {}
    for m, (U, D, s) in L.items():
        mm = re.match(r"lora_unet_layers_(\d+)_proj_(q|k|v|o)$", m)
        if mm: mods[(int(mm.group(1)), mm.group(2))] = (U, D, s)
        else: other[m] = fro2(U, D, s)
    r = {"rank": None, "mods": {}, "other": {}}
    # qkv 사본 검증
    chk = []
    for m in L:
        mm = re.match(r"lora_unet_layers_(\d+)_proj_qkv$", m)
        if mm:
            b = int(mm.group(1)); U, D, s = L[m]
            e2 = fro2(U, D, s); parts = sum(fro2(*mods[(b, t)]) for t in "qkv")
            chk.append(e2 / parts if parts else float("nan"))
    r["qkv_copy_ratio"] = (min(chk), max(chk)) if chk else None
    for m, e in other.items():
        if "_proj_qkv" in m and m.startswith("lora_unet_layers"): continue
        r["other"][m] = e
    for (b, t), (U, D, s) in sorted(mods.items()):
        W = baseW(b, t)
        e2 = fro2(U, D, s)
        sv = svals(U, D, s)
        dn = D.norm(dim=1); un = U.norm(dim=0)
        G = (D / dn.clamp_min(1e-12)[:, None]); G = G @ G.T
        off = (G - torch.diag(torch.diag(G))).abs().sum() / max(1, G.numel() - G.shape[0])
        # ΔW 와 W 의 코사인
        cosW = float((U * (W @ D.T)).sum()) * s / max(1e-12, math.sqrt(e2) * float(W.norm()))
        r["mods"][f"{b}.{t}"] = dict(e2=e2, rel=math.sqrt(e2) / float(W.norm()), sv=[float(x) for x in sv], s=s, r=D.shape[0],
                                     dn_mean=float(dn.mean()), dn_std=float(dn.std()), un_mean=float(un.mean()), un_std=float(un.std()),
                                     d_off=float(off), cosW=cosW, d_fro=float(D.norm()), u_fro=float(U.norm()))
    res[name] = r
    tot = sum(v["e2"] for v in r["mods"].values()); oth = sum(r["other"].values())
    print(f"{name:9s} mods {len(r['mods']):3d} rank {next(iter(r['mods'].values()))['r']} scale {next(iter(r['mods'].values()))['s']:.3f} |dW| {math.sqrt(tot):.2f} other |dW| {math.sqrt(oth):.2f} qkvcopy {r['qkv_copy_ratio']}", flush=True)
json.dump(res, open("w1.json", "w"))
