# 슬라이더 LoRA 의 "배율 2 에서 노이즈" 원인 확인 (2026-11-09)
# 같은 시드로 조건별 생성: LoRA 를 합치지 않고(GPU-003) 스텝마다·블록마다 배율을 바꾼다.
# 실행: venv\Scripts\python.exe -u my_moss\experiments\slider_noise\run_noise.py --lora <파일> [--out <폴더>]
import argparse
import json
import os
import re
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)

PROMPTS = [
    "1girl, solo, brown hair, twintails, white bikini, arms up, standing, cowboy shot, 1980s anime, retro style, simple white background",
    "1girl, solo, short black hair, white bikini, standing, full body, 1980s anime, retro style, simple white background",
]
SEEDS = [1, 2]
# (이름, 배율, σ 하한(이 σ 이상인 스텝에서만 LoRA), 뒤 블록 끄기 시작 번호)
CONDS = [
    ("base", 0.0, 0.0, None),
    ("all_x2", 2.0, 0.0, None),
    ("hi06_x2", 2.0, 0.6, None),
    ("nolate_x2", 2.0, 0.0, 34),
    ("hi06_nolate_x2", 2.0, 0.6, 34),
    ("hi06_x3", 3.0, 0.6, None),
    # 생성기 σ 일정(shift 5, 30스텝)은 σ ≥ 0.6 이 23스텝이라 위 조건은 거의 모든 스텝이다. 앞쪽만 쓰는 조건:
    ("hi08_x2", 2.0, 0.8, None),
    ("hi08_x3", 3.0, 0.8, None),
    ("hi09_x3", 3.0, 0.9, None),
    ("hi08_nolate_x3", 3.0, 0.8, 34),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "out"))
    ap.add_argument("--size", type=int, nargs=2, default=[1152, 896], help="H W")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--conds", default="", help="쉼표로 고른 조건 이름(비우면 전부)")
    ap.add_argument("--weights", default="", help="예) 1,1.5,2 : 조건 대신 원본 + 배율별(모든 스텝·모든 블록)로 만든다")
    a = ap.parse_args()
    global CONDS
    if a.weights:
        CONDS = [("base", 0.0, 0.0, None)] + [(f"w{w}", float(w), 0.0, None) for w in a.weights.split(",")]
    os.makedirs(a.out, exist_ok=True)

    import torch
    from PIL import Image
    import moss_image_minimal_inference as mi
    from library import moss_image_train_utils as tu, moss_image_utils
    from networks import lora_generic

    dev = torch.device("cuda")
    sys.argv = ["x", "--dit", "D:/AI/#shared/models/diffusion_models/moss_image_base_bf16.safetensors",
                "--vae", "D:/AI/#shared/models/vae/flux2-vae.safetensors",
                "--text_encoder", "D:/AI/#shared/models/clip/moss_image_qwen3.5_9b/model-00001-of-00004.safetensors",
                "--tokenizer_cache_dir", "D:/AI/#shared/models/clip/moss_image_qwen3.5_9b/tokenizer_cache",
                "--save_path", a.out, "--prompt", "x", "--convrot_int8", "--attn_mode", "flash", "--text_encoder_cpu"]
    args = mi.parse_args()

    t0 = time.time()
    cache_path = os.path.join(a.out, "te_cache.pt")
    if os.path.exists(cache_path):
        conds_cache = torch.load(cache_path)
    else:
        tok = moss_image_utils.load_tokenizer(args.tokenizer_cache_dir)
        te = mi.load_text_encoder(args, torch.device("cpu"))
        conds_cache = {}
        for p in PROMPTS:
            args.prompt, args.negative_prompt = p, ""
            mi.prepare_text_inputs(args, tok, te, torch.device("cpu"), conds_cache)
        del te
        torch.save(conds_cache, cache_path)
    print(f"text encoded {time.time() - t0:.0f}s", flush=True)

    dit = mi.load_dit_model(args, dev)
    net, sd = lora_generic.create_network_from_weights(1.0, a.lora, None, [], dit)
    net.apply_to([], dit, apply_text_encoder=False, apply_unet=True)
    print("load", net.load_state_dict(sd, strict=False), flush=True)
    net.to(dev, dtype=torch.bfloat16).eval()
    block_of = {}
    for l in net.unet_loras:
        m = re.search(r"layers_(\d+)_", l.lora_name)
        block_of[l] = int(m.group(1)) if m else -1
    print(f"loras {len(net.unet_loras)}", flush=True)

    def set_mult(m, late_from):
        for l in net.unet_loras:
            l.multiplier = 0.0 if (late_from is not None and block_of[l] >= late_from) else m

    H, W = a.size
    sigmas_all = tu.get_sampling_sigmas(a.steps, args.flow_shift).to(dev)
    pick = set(a.conds.split(",")) if a.conds else None
    for pi, prompt in enumerate(PROMPTS):
        pos_e, neg_e = conds_cache[prompt], conds_cache[""]
        pos, pos_m = moss_image_utils.pad_text_embeds([pos_e.to(dev)])
        neg, neg_m = moss_image_utils.pad_text_embeds([neg_e.to(dev)])
        pos, neg = pos.to(dit.dtype), neg.to(dit.dtype)
        for seed in SEEDS:
            for name, mult, smin, late in CONDS:
                if pick and name not in pick:
                    continue
                path = os.path.join(a.out, f"p{pi}_s{seed}_{name}.png")
                if os.path.exists(path):
                    continue
                t = time.time()
                g = torch.Generator(device="cpu").manual_seed(seed)
                lat = torch.randn((1, dit.latent_channels, H // 16, W // 16), generator=g, dtype=torch.float32).to(dev)
                with torch.no_grad():
                    for i in range(len(sigmas_all) - 1):
                        s = float(sigmas_all[i])
                        set_mult(mult if s >= smin else 0.0, late)
                        ts = (sigmas_all[i] * tu.NUM_TRAIN_TIMESTEPS).expand(1)
                        x = lat.to(dit.dtype)
                        pr = dit(x, ts, pos, pos_m).float()
                        un = dit(x, ts, neg, neg_m, skip_layers=tu.parse_skip_layers(args.uncond_skip_layers)).float()
                        pr = un + args.guidance_scale * (pr - un)
                        lat = tu.euler_step(lat, pr, sigmas_all, i)
                vae = getattr(main, "vae", None) or mi.load_vae(args, dev)
                main.vae = vae
                px = mi.decode_latents(vae, lat, dev)
                img = ((px.permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).astype("uint8")
                Image.fromarray(img).save(path)
                print(f"{os.path.basename(path)} {time.time() - t:.0f}s", flush=True)
    sig = [round(float(x), 3) for x in sigmas_all]
    with open(os.path.join(a.out, "sigmas.json"), "w") as f:
        json.dump(sig, f)
    print("done", flush=True)


if __name__ == "__main__":
    main()
