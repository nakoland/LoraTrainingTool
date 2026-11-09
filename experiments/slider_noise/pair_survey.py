# C 학습용 쌍 고르기: 16쌍의 합성 결과(학습 입력)를 나란히 놓고, 아래쪽 다리 사이 배경 변화와 위치를 잰다.
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np
from PIL import Image
import slider_pairs as sp
D = "D:/AI/training/source/thigh_gap/slider/pair"
OUT = os.path.join(os.path.dirname(__file__), "survey")
os.makedirs(OUT, exist_ok=True)
mask = sp.mask_options("auto", "neg", 0.55, 1.0)

def bg(a):
    mx, mn = a.max(2), a.min(2)
    return (mx > 215) & ((mx - mn) < 30)

def legs(a, r0=0.6):
    """아래 (1-r0) 줄마다 가운데 60% 안 몸 사이 배경: (넓이 %, 무게중심 x 비율, 몸 폭 비율 평균)"""
    b = bg(a)[int(a.shape[0] * r0):]
    h, w = b.shape; c0, c1 = int(w * .15), int(w * .85)
    tot, xs, widths = 0, [], []
    for row in b:
        body = np.where(~row[c0:c1])[0]
        if len(body) < 2: continue
        l, r = c0 + body[0], c0 + body[-1]
        gap = np.where(row[l:r])[0]
        tot += len(gap); widths.append((r - l) / w)
        if len(gap): xs.append((l + gap.mean()) / w)
    return tot / (h * w) * 100, (np.mean(xs) if xs else float("nan")), (np.mean(widths) if widths else float("nan"))

tiles = []
for it in sp.match_pairs(D, "neg")["pairs"]:
    pos, neg, m = sp.render_pair(it, 1024, 64, mask)
    P, N = np.asarray(pos, np.float32), np.asarray(neg, np.float32)
    gp, xp, wp = legs(P); gn, xn, wn = legs(N)
    eff = sp.effective_mask(it, mask)
    print(f"{it['index']:2d} {it['pos_name']:8s} mask={'file' if it['mask'] and eff else (eff['mode'] if eff else 'off'):4s}  size={pos.size}  gap-: {gn:5.2f}%  gap+: {gp:5.2f}%  d={gp - gn:+5.2f}  gapx={xp:.2f}  bodyw-={wn:.2f} bodyw+={wp:.2f}")
    W = 200; H = round(pos.height * W / pos.width)
    t = Image.new("RGB", (W * 2 + 2, H + 16), "black")
    t.paste(neg.resize((W, H)), (0, 16)); t.paste(pos.resize((W, H)), (W + 2, 16))
    from PIL import ImageDraw
    ImageDraw.Draw(t).text((4, 2), f"{it['index']} {it['neg_name']} -> {it['pos_name']}", fill="white")
    tiles.append(t)
cols = 4
rows = (len(tiles) + cols - 1) // cols
tw, th = max(t.width for t in tiles), max(t.height for t in tiles)
sheet = Image.new("RGB", (cols * (tw + 6), rows * (th + 6)), "gray")
for i, t in enumerate(tiles):
    sheet.paste(t, ((i % cols) * (tw + 6), (i // cols) * (th + 6)))
sheet.save(os.path.join(OUT, "pairs16.png"))
