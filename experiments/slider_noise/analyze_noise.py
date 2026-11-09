# run_noise.py 결과 비교: 배경 잡티(고주파), 다리 사이 배경 넓이, 원본 대비 변화량. 격자 그림도 만든다.
# 실행: python -X utf8 analyze_noise.py [out 폴더]
import glob
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "out")
CONDS = ["base", "all_x2", "nolate_x2", "hi06_x3", "hi08_x2", "hi08_x3", "hi09_x3", "hi08_nolate_x3"]


def load(p):
    return Image.open(p).convert("RGB")


def bg_mask(a):
    mx, mn = a.max(2), a.min(2)
    return (mx > 215) & ((mx - mn) < 30)


def speckle(img, ref_bg):
    """배경(원본에서도 배경인 곳)의 고주파 세기: |그림 − 흐린 그림| 평균(0~255)."""
    g = np.asarray(img.convert("L"), np.float32)
    b = np.asarray(img.convert("L").filter(ImageFilter.GaussianBlur(2)), np.float32)
    hf = np.abs(g - b)
    return float(hf[ref_bg].mean())


def inner_gap(a, r0=0.6):
    """그림 아래 (1 − r0) 부분에서, 줄마다 가운데 60% 안의 몸 사이에 있는 배경 비율(%)."""
    b = bg_mask(a)[int(a.shape[0] * r0):]
    h, w = b.shape
    c0, c1 = int(w * .2), int(w * .8)
    tot = 0
    for row in b:
        body = np.where(~row[c0:c1])[0]
        if len(body) < 2:
            continue
        tot += row[c0 + body[0]:c0 + body[-1]].sum()
    return tot / (h * w) * 100


def main():
    groups = sorted({os.path.basename(p).rsplit("_", 1)[0] for p in glob.glob(os.path.join(OUT, "p*_s*_base.png"))})
    print(f"{'그림':10s} " + " ".join(f"{c:>14s}" for c in CONDS))
    rows = {"잡티": [], "다리사이": [], "변화": []}
    for g in groups:
        imgs = {c: load(os.path.join(OUT, f"{g}_{c}.png")) for c in CONDS if os.path.exists(os.path.join(OUT, f"{g}_{c}.png"))}
        base = np.asarray(imgs["base"], np.float32)
        ref_bg = bg_mask(base)
        sp = {c: speckle(im, ref_bg & bg_mask(np.asarray(im, np.float32))) for c, im in imgs.items()}
        gap = {c: inner_gap(np.asarray(im, np.float32)) for c, im in imgs.items()}
        chg = {c: float(np.abs(np.asarray(im, np.float32) - base).mean()) for c, im in imgs.items()}
        print(f"{g:10s} 잡티    " + " ".join(f"{sp.get(c, float('nan')):14.2f}" for c in CONDS))
        print(f"{'':10s} 다리사이 " + " ".join(f"{gap.get(c, float('nan')):14.2f}" for c in CONDS))
        print(f"{'':10s} 변화    " + " ".join(f"{chg.get(c, float('nan')):14.1f}" for c in CONDS))
        # 격자: 조건별 전체(작게) + 아래쪽 확대
        W = 300
        tiles = []
        for c in CONDS:
            if c not in imgs:
                continue
            im = imgs[c]
            hgt = round(im.height * W / im.width)
            full = im.resize((W, hgt))
            low = im.crop((0, int(im.height * 0.55), im.width, im.height)).resize((W, round(im.height * 0.45 * W / im.width)))
            t = Image.new("RGB", (W, hgt + low.height + 4), "red")
            t.paste(full, (0, 0)); t.paste(low, (0, hgt + 4))
            tiles.append(t)
        sheet = Image.new("RGB", (sum(t.width + 4 for t in tiles), max(t.height for t in tiles)), "blue")
        x = 0
        for t in tiles:
            sheet.paste(t, (x, 0)); x += t.width + 4
        sheet.save(os.path.join(OUT, f"grid_{g}.png"))


if __name__ == "__main__":
    main()
