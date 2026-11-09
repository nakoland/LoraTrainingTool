# A/B/C 비교 학습용 프로필 만들기 (2026-11-09). 기준: profiles/moss261109_thigh_gap2
#   A: 뒤 블록 제외 8, 차이 배수 1.0, σ 0.6~1.0, 16쌍 × 반복 15 × 5에포크 = 1200스텝
#   B: A + σ 0.8~1.0
#   C: A 설정 + 비슷한 앞모습 5쌍(20·24·26·27·28)만, 반복 16 × 5에포크 = 400스텝
import json
import os
import shutil
import sys
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
MY = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, MY)
import moss_ui  # noqa: E402

BASE = "moss261109_thigh_gap2"
PAIR = "D:/AI/training/source/thigh_gap/slider/pair"
PAIR_C = "D:/AI/training/source/thigh_gap/slider/pair_c"
C_PAIRS = ["20", "24", "26", "27", "28"]
PROMPTS = (
    "1girl, solo, brown hair, twintails, white bikini, arms up, standing, cowboy shot, 1980s anime, retro style, simple white background --w 896 --h 1152 --s 30 --d 1\n"
    "1girl, solo, short black hair, white bikini, standing, full body, 1980s anime, retro style, simple white background --w 896 --h 1152 --s 30 --d 2\n"
)
COMMON = {
    "slider_skip_last_blocks": 8, "slider_pair_scale": 1.0, "slider_sigma_min": 0.6, "slider_sigma_max": 1.0,
    "max_train_epochs": 5, "save_every_n_epochs": 1, "sample_every_n_epochs": 5, "slider_sample_multipliers": "-1,1,2",
}
RUNS = {
    "A": {**COMMON, "slider_pair_repeats": 15},
    "B": {**COMMON, "slider_pair_repeats": 15, "slider_sigma_min": 0.8},
    "C": {**COMMON, "slider_pair_repeats": 16, "slider_pair_dir": PAIR_C},
}


def make_pair_c():
    if os.path.isdir(PAIR_C):
        shutil.rmtree(PAIR_C)
    os.makedirs(PAIR_C)
    for n in C_PAIRS:
        for f in (f"{n}.png", f"{n}a.png", f"{n}_mask.png"):
            if os.path.exists(os.path.join(PAIR, f)):
                shutil.copy2(os.path.join(PAIR, f), os.path.join(PAIR_C, f))
    with open(os.path.join(PAIR, "pair_masks.json"), encoding="utf-8") as fh:
        ovr = json.load(fh)
    keep = {k: v for k, v in ovr.items() if k.split(".")[0] in C_PAIRS}
    if keep:
        with open(os.path.join(PAIR_C, "pair_masks.json"), "w", encoding="utf-8") as fh:
            json.dump(keep, fh, ensure_ascii=False, indent=1)
    print("pair_c:", sorted(os.listdir(PAIR_C)))


def make_profile(tag, changes):
    name = f"moss261109_thigh_gap{tag}"
    src = os.path.join(MY, "profiles", BASE)
    dst = os.path.join(MY, "profiles", name)
    os.makedirs(dst, exist_ok=True)
    cfg_p, ds_p, pr_p = (os.path.join(dst, f"{name}{s}") for s in (".toml", "_dataset.toml", "_prompts.txt"))
    shutil.copy2(os.path.join(src, f"{BASE}_dataset.toml"), ds_p)
    with open(pr_p, "w", encoding="utf-8") as fh:
        fh.write(PROMPTS)
    with open(os.path.join(src, f"{BASE}.toml"), encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    vals = {"output_name": name, "dataset_config": ds_p.replace("\\", "/"), "sample_prompts": pr_p.replace("\\", "/"), **changes}
    for k, v in vals.items():
        lines = moss_ui.toml_set(lines, None, 0, k, v)
    text = "\n".join(lines)
    tomllib.loads(text)
    moss_ui.write_text_atomic(cfg_p, text)
    flat = moss_ui.flatten_config(tomllib.loads(text))
    print(name, {k: flat.get(k) for k in vals})
    return cfg_p


if __name__ == "__main__":
    make_pair_c()
    for tag, ch in RUNS.items():
        make_profile(tag, ch)
