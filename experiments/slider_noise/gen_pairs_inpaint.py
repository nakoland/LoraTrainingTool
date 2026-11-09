# 깨끗한 그림 쌍 만들기 (2026-11-09): 원본 모델로 '다리를 붙인' 그림(−)을 만들고, 같은 그림의 아래쪽만
# '다리 사이 간격' 프롬프트로 다시 그린다(+, 잠재 공간 인페인팅: 매 스텝 마스크 밖을 원래 그림의 노이즈 섞인 잠재로 되돌림).
# 같은 모델·같은 시드라 화풍·피부색이 같고, 차이는 마스크 안(하체)에만 생긴다.
# 실행: venv\Scripts\python.exe -u gen_pairs_inpaint.py --out <쌍 폴더> [--n 24] [--start 0.75]
import argparse
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)

HAIR = ["long black hair", "short brown hair", "twintails, brown hair", "ponytail, blonde hair", "bob cut, black hair", "long red hair"]
OUTFIT = ["white bikini", "navy one-piece swimsuit", "red bikini", "white panties and bra", "black one-piece swimsuit", "blue bikini"]
FRAME = ["cowboy shot, front view, standing", "full body, front view, standing", "front view, from chest to knees, standing"]
STYLE = ["1980s anime, retro style", "1990s anime", "anime screencap"]
NEG_LEGS = "legs together, thighs touching, knees together"
POS_LEGS = "legs apart, thigh gap, clear space between thighs, feet apart"
# --legs parallel: 골반부터 평행하게 벌어진 다리(V 자로 발끝만 벌어지지 않게)
POS_PARALLEL = "standing with legs slightly apart, legs straight and parallel, wide stance from the hips, thigh gap, clear space between thighs, feet shoulder-width apart"


def prompts(rng, pos_legs=POS_LEGS):
    base = f"1girl, solo, {rng.choice(HAIR)}, {rng.choice(OUTFIT)}, {rng.choice(FRAME)}, arms at sides, {rng.choice(STYLE)}, simple white background"
    return f"{base}, {NEG_LEGS}", f"{base}, {pos_legs}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--start", type=float, default=0.75, help="인페인팅을 시작할 σ (클수록 많이 바뀜)")
    ap.add_argument("--top", type=float, default=0.5, help="마스크 위 끝(그림 높이 비율)")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--cfg2", type=float, default=None, help="+ 그림(인페인팅) CFG. 비우면 기본값")
    ap.add_argument("--legs", default="apart", choices=["apart", "parallel"], help="+ 그림 다리 프롬프트")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import torch
    from PIL import Image
    import moss_image_minimal_inference as mi
    from library import moss_image_train_utils as tu, moss_image_utils

    dev = torch.device("cuda")
    sys.argv = ["x", "--dit", "D:/AI/#shared/models/diffusion_models/moss_image_base_bf16.safetensors",
                "--vae", "D:/AI/#shared/models/vae/flux2-vae.safetensors",
                "--text_encoder", "D:/AI/#shared/models/clip/moss_image_qwen3.5_9b/model-00001-of-00004.safetensors",
                "--tokenizer_cache_dir", "D:/AI/#shared/models/clip/moss_image_qwen3.5_9b/tokenizer_cache",
                "--save_path", a.out, "--prompt", "x", "--convrot_int8", "--attn_mode", "flash"]
    args = mi.parse_args()
    rng = random.Random(a.seed)
    jobs = [(i, *prompts(rng, POS_PARALLEL if a.legs == "parallel" else POS_LEGS)) for i in range(a.n)]

    t = time.time()
    tok = moss_image_utils.load_tokenizer(args.tokenizer_cache_dir)
    te = mi.load_text_encoder(args, torch.device("cpu"))
    conds = {}
    for _, pn, pp in jobs:
        for p in (pn, pp):
            args.prompt, args.negative_prompt = p, ""
            mi.prepare_text_inputs(args, tok, te, torch.device("cpu"), conds)
    del te
    print(f"text encoded {time.time() - t:.0f}s", flush=True)

    dit = mi.load_dit_model(args, dev)
    vae = mi.load_vae(args, dev)
    skip = tu.parse_skip_layers(args.uncond_skip_layers)
    H, W, steps = 1152, 896, 30
    sig = tu.get_sampling_sigmas(steps, args.flow_shift).to(dev)
    neg_e, neg_m = moss_image_utils.pad_text_embeds([conds[""].to(dev)])
    neg_e = neg_e.to(dit.dtype)

    def emb(p):
        e, m = moss_image_utils.pad_text_embeds([conds[p].to(dev)])
        return e.to(dit.dtype), m

    def step_pred(lat, i, pe, pm, cfg=None):
        ts = (sig[i] * tu.NUM_TRAIN_TIMESTEPS).expand(1)
        x = lat.to(dit.dtype)
        pr = dit(x, ts, pe, pm).float()
        un = dit(x, ts, neg_e, neg_m, skip_layers=skip).float()
        return un + (cfg or args.guidance_scale) * (pr - un)

    def decode(lat):
        px = mi.decode_latents(vae, lat, dev)
        return Image.fromarray(((px.permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).astype("uint8"))

    hl, wl = H // 16, W // 16
    m = torch.zeros((1, 1, hl, wl), device=dev)
    m[..., int(hl * a.top):, :] = 1.0
    i0 = max(0, int((sig > a.start).sum().item()) - 1) if a.start < 1.0 else 0  # 시작 스텝(1.0 이면 처음부터)
    with open(os.path.join(a.out, "prompts.txt"), "w", encoding="utf-8") as fh:
        for i, pn, pp in jobs:
            fh.write(f"{i + 1}\t{pn}\n{i + 1}a\t{pp}\n")
    for i, pn, pp in jobs:
        tt = time.time()
        g = torch.Generator(device="cpu").manual_seed(a.seed + i)
        noise = torch.randn((1, dit.latent_channels, hl, wl), generator=g, dtype=torch.float32).to(dev)
        lat = noise.clone()
        pe, pm = emb(pn)
        with torch.no_grad():
            for k in range(len(sig) - 1):
                lat = tu.euler_step(lat, step_pred(lat, k, pe, pm), sig, k)
            x0 = lat.clone()
            # + : σ_start 에서 원래 그림 + 같은 노이즈로 다시 시작, 마스크 밖은 매 스텝 원래 그림 궤적으로 되돌린다
            s0 = sig[i0]
            lat = (1 - s0) * x0 + s0 * noise
            pe2, pm2 = emb(pp)
            for k in range(i0, len(sig) - 1):
                lat = tu.euler_step(lat, step_pred(lat, k, pe2, pm2, a.cfg2), sig, k)
                sn = sig[k + 1]
                keep = (1 - sn) * x0 + sn * noise
                lat = m * lat + (1 - m) * keep
        decode(x0).save(os.path.join(a.out, f"{i + 1}.png"))
        decode(lat).save(os.path.join(a.out, f"{i + 1}a.png"))
        mk = Image.fromarray((m[0, 0].cpu().numpy() * 255).astype("uint8")).resize((W, H), Image.NEAREST)
        mk.save(os.path.join(a.out, f"{i + 1}_mask.png"))
        print(f"pair {i + 1} {time.time() - tt:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
