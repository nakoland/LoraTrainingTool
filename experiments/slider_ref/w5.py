# 새 슬라이더의 가중치 분포를 참고·이전 것과 비교 (CPU)
import re, sys, math, torch
from safetensors import safe_open
sys.stdout.reconfigure(encoding="utf-8")
torch.set_grad_enabled(False)
LD = "D:/AI/#shared/models/lora/moss/"; OD = "O:/Ai/training/tool/sd-scripts-moss/my_moss/output/"
F = {"Thighs2": LD + "Thighs_SldierMoss2-held-remap15.safetensors", "Hips": LD + "Hips_SliderMoss-held.safetensors",
     "fiz": LD + "moss261116_fiz.safetensors", "fizhold10": LD + "moss261117_fizhold.safetensors",
     "new-10": OD + "moss261117newteset-000010.safetensors", "new-15": OD + "moss261117newteset-000015.safetensors", "new": OD + "moss261117newteset.safetensors"}
G = [(0, 8), (8, 16), (16, 24), (24, 34), (34, 42)]
print(f"{'name':10s} |dW|   0-7  8-15 16-23 24-33 34-41 |   q    k    v    o | top1  stable-rank")
for n, p in F.items():
    E = {}; sv1 = []; srk = []
    with safe_open(p, "pt") as f:
        ks = set(f.keys())
        for k in ks:
            m = re.match(r"lora_unet_layers_(\d+)_proj_(q|k|v|o)\.lora_down\.weight$", k)
            if not m: continue
            b, t = int(m.group(1)), m.group(2); base = k[:-len(".lora_down.weight")]
            D_ = f.get_tensor(k).float(); U = f.get_tensor(base + ".lora_up.weight").float()
            a = float(f.get_tensor(base + ".alpha").float()) if base + ".alpha" in ks else D_.shape[0]
            s = a / D_.shape[0]
            _, Ru = torch.linalg.qr(U); _, Rd = torch.linalg.qr(D_.T)
            sv = torch.linalg.svdvals(Ru @ Rd.T) * s
            e = float((sv ** 2).sum()); E[(b, t)] = e
            sv1.append(float(sv[0] ** 2) / e); srk.append(e / float(sv[0] ** 2))
    tot = sum(E.values())
    g = [sum(v for (b, t), v in E.items() if a <= b < c) / tot * 100 for a, c in G]
    ty = [sum(v for (b, t), v in E.items() if t == x) / tot * 100 for x in "qkvo"]
    print(f"{n:10s} {math.sqrt(tot):5.2f} " + " ".join(f"{x:5.1f}" for x in g) + " | " + " ".join(f"{x:4.1f}" for x in ty) + f" | {sum(sv1)/len(sv1)*100:4.1f}  {sum(srk)/len(srk):5.2f}")
