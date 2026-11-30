# 슬라이더 LoRA 여러 개를 같은 프롬프트·시드·배율로 생성하고 지표를 남긴다 (모델은 한 번만 올린다).
# 실행: venv\Scripts\python.exe -u eval_lora.py --out <폴더> --weights 1,1.5,2 [--preset user] <lora.safetensors> ...
# --preset: user(기본, 사용자 ComfyUI: SFT bf16, dpmpp_2m + beta57 50스텝, CFG 3.5, 사용자 네거티브) /
#           fizgig(SFT, res_multistep + simple 30스텝, CFG 4, SLG 22 앞 절반, Fizgig 네거티브) /
#           official(예전 평가: base INT8, Euler 30스텝, CFG 3, 네거티브 없음, 22번 블록 건너뜀). 프리셋마다 --out 을 따로 쓴다.
# 결과: <out>/base/*.png(원본, 한 번만), <out>/<LoRA 이름>/*.png, <out>/metrics.jsonl, <out>/<LoRA 이름>_grid.png
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)

PROMPTS = [
    "1girl, solo, brown hair, twintails, white bikini, arms up, standing, cowboy shot, 1980s anime, retro style, simple white background",
    "1girl, solo, short black hair, white bikini, standing, full body, 1980s anime, retro style, simple white background",
    "1girl, solo, long hair, navy one-piece swimsuit, standing, front view, arms at sides, thighs, cowboy shot, 1990s anime, simple white background",
]
SEEDS = [1, 2]
SIZE = (1152, 896)  # H, W
STEPS = 30


# ---------------------------------------------------------------- 지표
def bg_mask(a):
    mx, mn = a.max(2), a.min(2)
    return (mx > 215) & ((mx - mn) < 30)


def inner_gap(a, r0=0.6):
    """아래 (1 − r0) 부분에서 줄마다 가운데 70% 안 몸 사이 배경 비율(%)."""
    b = bg_mask(a)[int(a.shape[0] * r0):]
    h, w = b.shape
    c0, c1 = int(w * .15), int(w * .85)
    tot = 0
    for row in b:
        body = np.where(~row[c0:c1])[0]
        if len(body) < 2:
            continue
        tot += row[c0 + body[0]:c0 + body[-1]].sum()
    return tot / (h * w) * 100


def haze(a):
    """아래 절반에서 옅게 바랜 픽셀(밝고 채도가 낮지만 배경은 아닌) 비율(%). 하체가 반투명해지면 커진다."""
    low = a[int(a.shape[0] * 0.5):]
    mx, mn = low.max(2), low.min(2)
    v, s = mx / 255, (mx - mn) / np.maximum(mx, 1)
    return float(((v > 0.85) & (s > 0.03) & (s < 0.2)).mean() * 100)


def metrics(img, base):
    a, b = np.asarray(img, np.float32), np.asarray(base, np.float32)
    h = a.shape[0]
    return {
        "gap": round(inner_gap(a), 3), "haze": round(haze(a), 3),
        "upper": round(float(np.abs(a[: int(h * 0.45)] - b[: int(h * 0.45)]).mean()), 2),
        "change": round(float(np.abs(a - b).mean()), 2),
    }


# ---------------------------------------------------------------- 생성
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("loras", nargs="*")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="1,1.5,2")
    ap.add_argument("--preset", default="user", choices=["user", "fizgig", "official"])
    ap.add_argument("--dit", default=None, help="DiT 파일(비우면 프리셋: user·fizgig 는 SFT bf16, official 은 base)")
    ap.add_argument("--negative", default=None, help="네거티브(비우면 프리셋 값)")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "base"), exist_ok=True)
    weights = [float(w) for w in a.weights.split(",")]

    import torch
    from PIL import Image
    import moss_image_minimal_inference as mi
    from library import moss_image_train_utils as tu, moss_image_utils
    from networks import lora_generic
    sys.path.insert(0, os.path.join(ROOT, "my_moss"))
    import moss_sampling as ms

    P = ms.PRESETS[a.preset]
    dit_path = a.dit or ("D:/AI/#shared/models/diffusion_models/moss_image_base_bf16.safetensors" if a.preset == "official"
                         else "D:/AI/#shared/models/diffusion_models/moss_image_sft_bf16.safetensors")
    negative = ms.strip_weights(a.negative if a.negative is not None else
                                {"user": ms.USER_NEGATIVE, "fizgig": ms.DEFAULT_NEGATIVE, "official": ""}[a.preset])
    print(f"preset {a.preset}: {P}, dit {os.path.basename(dit_path)}, negative '{negative}'", flush=True)

    dev = torch.device("cuda")
    sys.argv = ["x", "--dit", dit_path,
                "--vae", "D:/AI/#shared/models/vae/flux2-vae.safetensors",
                "--text_encoder", "D:/AI/#shared/models/clip/moss_image_qwen3.5_9b/model-00001-of-00004.safetensors",
                "--tokenizer_cache_dir", "D:/AI/#shared/models/clip/moss_image_qwen3.5_9b/tokenizer_cache",
                "--save_path", a.out, "--prompt", "x", "--attn_mode", "flash"] + (["--convrot_int8"] if a.preset == "official" else [])
    args = mi.parse_args()

    cache_path = os.path.join(a.out, "te_cache.pt")
    conds = torch.load(cache_path) if os.path.exists(cache_path) else {}
    need = [p for p in PROMPTS + [negative] if p not in conds]
    if need:
        t = time.time()
        tok = moss_image_utils.load_tokenizer(args.tokenizer_cache_dir)
        te = mi.load_text_encoder(args, torch.device("cpu"))
        for p in PROMPTS:
            args.prompt, args.negative_prompt = p, negative
            mi.prepare_text_inputs(args, tok, te, torch.device("cpu"), conds)
        del te
        torch.save(conds, cache_path)
        print(f"text encoded {time.time() - t:.0f}s", flush=True)

    dit = mi.load_dit_model(args, dev)
    vae = mi.load_vae(args, dev)
    official_skip = tu.parse_skip_layers(args.uncond_skip_layers) if a.preset == "official" else ()
    sig = ms.get_sigmas(P["scheduler"], P["steps"], args.flow_shift)
    baseline_fwd = {id(m) for m in dit.modules() if "forward" in m.__dict__}
    embeds = []
    for p in PROMPTS:
        pos, pm = moss_image_utils.pad_text_embeds([conds[p].to(dev)])
        neg, nm = moss_image_utils.pad_text_embeds([conds[negative].to(dev)])
        embeds.append((pos.to(dit.dtype), pm, neg.to(dit.dtype), nm))

    def gen(pi, seed):
        pos, pm, neg, nm = embeds[pi]
        g = torch.Generator(device="cpu").manual_seed(seed)
        lat = torch.randn((1, dit.latent_channels, SIZE[0] // 16, SIZE[1] // 16), generator=g, dtype=torch.float32).to(dev)
        den = ms.make_denoiser(dit, pos, pm, neg, nm, P["cfg"], args.flow_shift, slg_layers=(22,) if P["slg"] else (),
                               slg_start=0.0, slg_end=0.5, official_skip=official_skip)
        with torch.no_grad():
            lat = ms.sample(den, lat, sig, P["sampler"])
        px = mi.decode_latents(vae, lat, dev)
        return Image.fromarray(((px.permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).astype("uint8"))

    bases = {}
    for pi in range(len(PROMPTS)):
        for seed in SEEDS:
            path = os.path.join(a.out, "base", f"p{pi}_s{seed}.png")
            if not os.path.exists(path):
                gen(pi, seed).save(path)
                print(f"base {os.path.basename(path)}", flush=True)
            bases[(pi, seed)] = Image.open(path).convert("RGB")

    for lf in a.loras:
        name = os.path.splitext(os.path.basename(lf))[0]
        od = os.path.join(a.out, name)
        os.makedirs(od, exist_ok=True)
        t0 = time.time()
        net, sd = lora_generic.create_network_from_weights(1.0, lf, None, [], dit)
        net.apply_to([], dit, apply_text_encoder=False, apply_unet=True)
        net.load_state_dict(sd, strict=False)
        net.to(dev, dtype=torch.bfloat16).eval()
        rows = []
        for w in weights:
            net.set_multiplier(w)
            for pi in range(len(PROMPTS)):
                for seed in SEEDS:
                    path = os.path.join(od, f"p{pi}_s{seed}_w{w:g}.png")
                    img = Image.open(path).convert("RGB") if os.path.exists(path) else gen(pi, seed)
                    img.save(path)
                    m = metrics(img, bases[(pi, seed)])
                    mb = metrics(bases[(pi, seed)], bases[(pi, seed)])
                    rows.append({"lora": name, "prompt": pi, "seed": seed, "weight": w, **m,
                                 "gap_base": mb["gap"], "haze_base": mb["haze"]})
        with open(os.path.join(a.out, "metrics.jsonl"), "a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        # 원래 forward 로 되돌린다(LoRA 모듈이 바꿔 끼운 인스턴스 forward 를 지움)
        for m in dit.modules():
            if "forward" in m.__dict__ and id(m) not in baseline_fwd:
                del m.forward
        del net, sd
        torch.cuda.empty_cache()
        make_grid(a.out, name, weights)
        print(f"lora {name} {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


def make_grid(out, name, weights):
    from PIL import Image
    W = 220
    rows = []
    for pi in range(len(PROMPTS)):
        for seed in SEEDS:
            cells = [Image.open(os.path.join(out, "base", f"p{pi}_s{seed}.png"))]
            cells += [Image.open(os.path.join(out, name, f"p{pi}_s{seed}_w{w:g}.png")) for w in weights]
            H = round(cells[0].height * W / cells[0].width)
            row = Image.new("RGB", (len(cells) * (W + 3), H), "blue")
            for i, c in enumerate(cells):
                row.paste(c.convert("RGB").resize((W, H)), (i * (W + 3), 0))
            rows.append(row)
    sheet = Image.new("RGB", (rows[0].width, sum(r.height + 3 for r in rows)), "red")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y)); y += r.height + 3
    sheet.save(os.path.join(out, f"{name}_grid.png"))


if __name__ == "__main__":
    main()
