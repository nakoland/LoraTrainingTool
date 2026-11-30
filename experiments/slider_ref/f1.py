# 슬라이더 LoRA 의 반응 시험 (GPU): 같은 노이즈 잠재에서 배율별 속도 예측 차이 → 비례·대칭·작용 위치, 활성값 분해
import json, math, os, re, sys, time
import torch, torch.nn.functional as F
ROOT = "O:/Ai/training/tool/sd-scripts-moss"
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/my_moss")
HERE = os.path.dirname(os.path.abspath(__file__))
LD = "D:/AI/#shared/models/lora/moss/"
OD = ROOT + "/my_moss/output/"
LORAS = {
    "Breasts": LD + "BreastsMoss-v2-join-T5T-T4bE.safetensors", "Thighs2": LD + "Thighs_SldierMoss2-held-remap15.safetensors",
    "Abs": LD + "Abs_SldierMoss-held400-noop3-wpA.safetensors", "Hips": LD + "Hips_SliderMoss-held.safetensors",
    "Waist": LD + "Waist_SldierMoss-held-dark-clean-x2.safetensors", "Weight": LD + "WeightMoss-W3-ema.safetensors",
    "tg_A-05": OD + "moss261110_thigh_gap-000005.safetensors", "gap2": LD + "moss261109_thigh_gap2.safetensors",
    "fiz": LD + "moss261116_fiz.safetensors", "aitool": LD + "moss261116_aitool.safetensors", "fiz3": LD + "moss261116_fiz3.safetensors",
}
PROMPTS = {
    "full": "1girl, solo, adult woman, short black hair, white t-shirt, denim shorts, standing, full body, simple white background, anime style",
    "cowboy": "1girl, solo, adult woman, long brown hair, red one-piece swimsuit, standing, cowboy shot, beach, blue sky, anime style",
    "car": "a red sports car parked on a mountain road at sunset, no humans, scenery, anime style",
}
SIGMAS = [0.95, 0.8, 0.6, 0.4, 0.2]
MULTS = [-2.0, -1.0, 0.5, 1.0, 2.0]
W, H = 768, 1024
dev = torch.device("cuda")

import moss_image_minimal_inference as mi
import moss_sampling as ms
from library import moss_image_utils, moss_image_train_utils as tu
sys.argv = ["x", "--dit", "D:/AI/#shared/models/diffusion_models/moss_image_base_bf16.safetensors", "--vae", "D:/AI/#shared/models/vae/flux2-vae.safetensors",
            "--text_encoder", "D:/AI/#shared/models/clip/moss_image_qwen3.5_9b/model-00001-of-00004.safetensors",
            "--tokenizer_cache_dir", "D:/AI/#shared/models/clip/moss_image_qwen3.5_9b/tokenizer_cache", "--save_path", HERE, "--prompt", "x", "--attn_mode", "flash"]
args = mi.parse_args()
t0 = time.time()
cp = os.path.join(HERE, "te.pt")
if os.path.exists(cp):
    conds = torch.load(cp)
else:
    tok = moss_image_utils.load_tokenizer(args.tokenizer_cache_dir)
    te = mi.load_text_encoder(args, torch.device("cpu"))
    texts = list(PROMPTS.values()) + [""]
    embeds = mi.encode_prompts(tok, te, texts, args.max_token_length, torch.device("cpu"))
    conds = dict(zip(texts, embeds)); del te
    torch.save(conds, cp)
print(f"text ok {time.time()-t0:.0f}s", flush=True)
dit = mi.load_dit_model(args, dev)
print(f"dit ok {time.time()-t0:.0f}s dtype {dit.dtype}", flush=True)

CAP = {"on": False, "stats": {}, "n_img": 0}


class Hook:
    def __init__(self, org, name):
        self.org, self.name, self.ad, self.mult = org, name, None, 0.0

    def __call__(self, x, *a, **k):
        y = self.org(x, *a, **k)
        if self.ad is None:
            return y
        d, u, s = self.ad
        if CAP["on"]:
            xf = x.float().reshape(-1, x.shape[-1]); n = CAP["n_img"]
            df, uf = d.float(), u.float(); G = uf.T @ uf

            def en(z):
                return float(((z @ G) * z).sum()) * s * s
            z = xf @ df.T
            st = {"all": en(z), "base": float(y.float().pow(2).sum()), "ntok": xf.shape[0]}
            if xf.shape[0] > n:
                zi, zt = z[:n], z[n:]
                st.update(img=en(zi), txt=en(zt), img_const=en(zi.mean(0, keepdim=True)) * n, txt_const=en(zt.mean(0, keepdim=True)) * (xf.shape[0] - n),
                          base_img=float(y.float().reshape(-1, y.shape[-1])[:n].pow(2).sum()))
            CAP["stats"][self.name] = st
        if self.mult == 0.0:
            return y
        return y + F.linear(F.linear(x.to(d.dtype), d), u).to(y.dtype) * (s * self.mult)


hooks = {}
for name, m in dit.named_modules():
    if isinstance(m, torch.nn.Linear):
        hk = Hook(m.forward, name); m.forward = hk; hooks["lora_unet_" + name.replace(".", "_")] = hk


def set_lora(path):
    from safetensors.torch import load_file
    for hk in hooks.values():
        hk.ad = None
    if not path:
        return 0
    sd = load_file(path); n = 0
    for k in sd:
        if not k.endswith(".lora_down.weight"):
            continue
        nm = k[:-len(".lora_down.weight")]
        if nm not in hooks:
            continue
        d, u = sd[k], sd[nm + ".lora_up.weight"]; r = d.shape[0]
        a = float(sd[nm + ".alpha"]) if nm + ".alpha" in sd else float(r)
        hooks[nm].ad = (d.to(dev, torch.bfloat16), u.to(dev, torch.bfloat16), a / r); n += 1
    return n


def set_mult(m):
    for hk in hooks.values():
        hk.mult = m


def emb(text):
    e, m = moss_image_utils.pad_text_embeds([conds[text].to(dev)])
    return e.to(dit.dtype), m


neg, nm = emb("")
h, w = H // 16, W // 16
CAP["n_img"] = h * w
# 1) 원본 그림(x0)
x0s = {}
xp = os.path.join(HERE, "x0.pt")
if os.path.exists(xp):
    x0s = torch.load(xp)
else:
    set_lora(None)
    sig = ms.get_sigmas("simple", 24, args.flow_shift)
    for i, (pn, pt) in enumerate(PROMPTS.items()):
        pos, pm = emb(pt)
        den = ms.make_denoiser(dit, pos, pm, neg, nm, 3.5, args.flow_shift)
        g = torch.Generator(device="cpu").manual_seed(100 + i)
        lat = torch.randn((1, dit.latent_channels, h, w), generator=g, dtype=torch.float32).to(dev)
        with torch.no_grad():
            lat = ms.sample(lambda x, s, st: den(x, s, st), lat, sig, "euler")
        x0s[pn] = lat.cpu()
    torch.save(x0s, xp)
    vae = mi.load_vae(args, dev)
    from PIL import Image
    for pn, lat in x0s.items():
        px = mi.decode_latents(vae, lat.to(dev), dev)
        Image.fromarray(((px.permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).astype("uint8")).save(os.path.join(HERE, f"x0_{pn}.png"))
    del vae; torch.cuda.empty_cache()
print(f"x0 ok {time.time()-t0:.0f}s", flush=True)


def vel(x, s, pos, pm):
    ts = (torch.tensor(s, device=dev) * tu.NUM_TRAIN_TIMESTEPS).expand(1)
    with torch.no_grad():
        return dit(x.to(dit.dtype), ts, pos, pm).float()


def cos(a, b):
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-20))


res = {}
g = torch.Generator(device="cpu").manual_seed(7)
eps = {pn: torch.randn((1, dit.latent_channels, h, w), generator=g, dtype=torch.float32).to(dev) for pn in PROMPTS}
for ln, path in LORAS.items():
    n = set_lora(path); R = {}
    for pn, pt in PROMPTS.items():
        pos, pm = emb(pt); x0 = x0s[pn].to(dev)
        for s in SIGMAS:
            xt = (1 - s) * x0 + s * eps[pn]
            set_mult(0.0); CAP["on"] = (pn == "full" and s in (0.8, 0.4)); CAP["stats"] = {}
            v0 = vel(xt, s, pos, pm); CAP["on"] = False
            cap = CAP["stats"]
            d = {}
            for m in MULTS:
                set_mult(m); d[m] = vel(xt, s, pos, pm) - v0
            # 빈 프롬프트(CFG 의 네거티브 쪽)에서의 반응
            set_mult(0.0); u0 = vel(xt, s, neg, nm); set_mult(1.0); du = vel(xt, s, neg, nm) - u0
            e = d[1.0].pow(2).sum(1)[0]  # [h, w]
            tot = float(e.sum())
            flat = e.flatten().sort(descending=True).values
            odd, even = (d[1.0] - d[-1.0]) / 2, (d[1.0] + d[-1.0]) / 2
            low = F.avg_pool2d(d[1.0], 4)
            r = dict(rel=float(d[1.0].norm() / v0.norm()), anti=cos(d[1.0], -d[-1.0]), lin2=cos(d[1.0], d[2.0]), ratio2=float(d[2.0].norm() / d[1.0].norm()),
                     ratio05=float(d[0.5].norm() / d[1.0].norm()), lin05=cos(d[1.0], d[0.5]), ratio_m2=float(d[-2.0].norm() / d[-1.0].norm()), even=float(even.norm() / odd.norm()),
                     top10=float(flat[: len(flat) // 10].sum() / tot), bands=[float(e[i * h // 4:(i + 1) * h // 4].sum() / tot) for i in range(4)],
                     lowfreq=float(low.pow(2).sum() * 16 / d[1.0].pow(2).sum()), uncond_rel=float(du.norm() / u0.norm()), uncond_cos=cos(du, d[1.0]),
                     map=[[round(float(v) / tot * 1000, 1) for v in row] for row in F.avg_pool2d(e[None, None], 8)[0, 0] * 64])
            if cap:
                im = [v for v in cap.values() if "img" in v]

                def typ(t, key):
                    return sum(v[key] for k, v in cap.items() if k.endswith("proj." + t) and "img" in v)
                r["act"] = dict(img_share=sum(v["img"] for v in im) / max(1e-20, sum(v["img"] + v["txt"] for v in im)),
                                img_const=sum(v["img_const"] for v in im) / max(1e-20, sum(v["img"] for v in im)),
                                txt_const=sum(v["txt_const"] for v in im) / max(1e-20, sum(v["txt"] for v in im)),
                                rel_out=math.sqrt(sum(v["img"] for v in im) / sum(v["base_img"] for v in im)),
                                per_type={t: math.sqrt(typ(t, "img") / max(1e-20, typ(t, "base_img"))) for t in "qkvo"},
                                per_type_const={t: typ(t, "img_const") / max(1e-20, typ(t, "img")) for t in "qkvo"})
            R[f"{pn}@{s}"] = r
    res[ln] = R
    json.dump(res, open(os.path.join(HERE, "f1.json"), "w"))
    print(f"{ln} mods {n} done {time.time()-t0:.0f}s", flush=True)
