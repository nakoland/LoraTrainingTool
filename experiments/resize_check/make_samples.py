"""학습 이미지가 리사이즈·잘림·VAE 를 거치면 어떻게 보이는지 비교 이미지로 저장한다.

리사이즈와 잘림은 학습 코드(BucketManager.select_bucket, trim_and_resize_if_required)를 그대로 쓴다.
VAE 복원은 학습이 쓰는 캐시(*_moss.npz)의 latent 를 CPU 로 디코딩한 것이다.

사용법: venv\\Scripts\\python.exe my_moss\\experiments\\resize_check\\make_samples.py
"""
import ctypes
import glob
import os
import re
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding="utf-8")
from library import flux2_vae
from library.dataset import BucketManager
from library.utils import trim_and_resize_if_required

DATA = "D:/AI/training/source/fable/training/fable_nearest_2x/10_fable0911"
VAE = "D:/AI/#shared/models/vae/flux2-vae.safetensors"
OUT = os.path.join(os.path.dirname(__file__), "out")
PICKS = 2  # 항목별 이미지 수
FULL_H = 900
DETAIL = 680
WINDOW = 256  # 세부 비교 영역(학습 이미지 기준 픽셀)
FONT = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 22)
FONT_S = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 18)


def plan(manager, w, h):
    reso, rs, _ = manager.select_bucket(w, h)
    return {"reso": reso, "rs": rs, "scale": rs[0] / w, "crop": 1 - reso[0] * reso[1] / (rs[0] * rs[1])}


def crop_rect(p):
    """리사이즈된 이미지에서 남는 영역 (l, t, r, b). trim_and_resize_if_required 의 가운데 자르기와 같다."""
    l = (p["rs"][0] - p["reso"][0]) // 2
    t = (p["rs"][1] - p["reso"][1]) // 2
    return l, t, l + p["reso"][0], t + p["reso"][1]


def labeled(img, title, sub):
    pad = 62
    canvas = Image.new("RGB", (img.width, img.height + pad), (24, 24, 22))
    canvas.paste(img, (0, pad))
    d = ImageDraw.Draw(canvas)
    d.text((6, 2), title, font=FONT, fill=(240, 240, 235))
    d.text((6, 33), sub, font=FONT_S, fill=(190, 190, 180))
    return canvas


def row(panels, path):
    w = sum(p.width for p in panels) + 12 * (len(panels) - 1)
    h = max(p.height for p in panels)
    canvas = Image.new("RGB", (w, h), (24, 24, 22))
    x = 0
    for p in panels:
        canvas.paste(p, (x, 0))
        x += p.width + 12
    canvas.save(path)


def fit_h(img):
    s = FULL_H / img.height
    return img.resize((max(1, int(img.width * s)), FULL_H), Image.LANCZOS)


def mark_cropped(orig, p):
    """원본에서 학습 때 잘려 나가는 부분을 붉게 표시한다."""
    l, t, r, b = [v / p["scale"] for v in crop_rect(p)]
    a = np.array(orig).astype(np.float32)
    mask = np.ones(a.shape[:2], bool)
    mask[int(t):int(np.ceil(b)), int(l):int(np.ceil(r))] = False
    a[mask] = a[mask] * 0.35 + np.array([230, 40, 40]) * 0.65
    return Image.fromarray(a.astype(np.uint8))


def busiest_window(img):
    """선이 가장 많은 영역을 고른다. 세부 비교는 그래야 차이가 보인다."""
    g = np.array(img.convert("L"), dtype=np.float32)
    edge = np.abs(np.diff(g, axis=0))[:, :-1] + np.abs(np.diff(g, axis=1))[:-1, :]
    best, pos = -1, (0, 0)
    for y in range(0, max(1, edge.shape[0] - WINDOW), WINDOW // 4):
        for x in range(0, max(1, edge.shape[1] - WINDOW), WINDOW // 4):
            v = edge[y:y + WINDOW, x:x + WINDOW].mean()
            if v > best:
                best, pos = v, (x, y)
    return pos


def main():
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # 학습에 양보
    torch.set_num_threads(6)
    os.makedirs(OUT, exist_ok=True)

    now = BucketManager(False, (1024, 1024), 512, 2048, 64)
    now.make_buckets()
    kohya = BucketManager(True, (1024, 1024), 64, 2048, 32)
    items = []
    for path in sorted(glob.glob(DATA + "/*.png")):
        with Image.open(path) as im:
            w, h = im.size
        items.append({"path": path, "w": w, "h": h, "now": plan(now, w, h), "kohya": plan(kohya, w, h)})

    picks, used = [], set()

    def take(label, ordered, n=PICKS):
        c = 0
        for it in ordered:
            if it["path"] in used:
                continue
            used.add(it["path"])
            picks.append((label, it))
            c += 1
            if c == n:
                return

    take("확대", sorted(items, key=lambda i: -i["now"]["scale"]))
    take("축소", sorted(items, key=lambda i: i["now"]["scale"]))
    take("잘림", sorted(items, key=lambda i: -i["now"]["crop"]))
    med = sorted(items, key=lambda i: i["now"]["scale"])[len(items) // 2]
    take("보통", [med], 1)

    print("VAE 로드", flush=True)
    vae = flux2_vae.load_flux2_vae(VAE, dtype=torch.float32, device="cpu", disable_mmap=False)
    vae.eval()

    lines = []
    for n, (label, it) in enumerate(picks, 1):
        t0 = time.time()
        name = os.path.splitext(os.path.basename(it["path"]))[0]
        arr = np.array(Image.open(it["path"]).convert("RGB"), np.uint8)
        orig = Image.fromarray(arr)
        p, k = it["now"], it["kohya"]
        cur = Image.fromarray(trim_and_resize_if_required(False, arr, p["reso"], p["rs"])[0])
        koh = Image.fromarray(trim_and_resize_if_required(False, arr, k["reso"], k["rs"])[0])

        npz = glob.glob(glob.escape(os.path.splitext(it["path"])[0]) + "_*_moss.npz")[0]
        z = np.load(npz)
        key = [x for x in z.files if x.startswith("latents_")][0]
        lh, lw = map(int, re.search(r"(\d+)x(\d+)", key).groups())
        assert (lw * 8, lh * 8) == tuple(p["reso"]), (key, p["reso"])
        with torch.no_grad():
            px = vae.decode(torch.from_numpy(z[key]).float()[None])
        rec = Image.fromarray(((px[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy())

        sub = lambda q, im: f"{im.width}×{im.height}  {im.width * im.height / 1e6:.2f}MP  배율 {q['scale']:.2f}  잘림 {q['crop'] * 100:.1f}%"
        base = f"{n:02d}_{label}_{name[:40]}"
        row([
            labeled(fit_h(mark_cropped(orig, p)), "원본 (붉은 곳이 잘림)", f"{it['w']}×{it['h']}  {it['w'] * it['h'] / 1e6:.2f}MP"),
            labeled(fit_h(cur), "지금 설정", sub(p, cur)),
            labeled(fit_h(koh), "kohya 방식 (no_upscale, 간격 32)", sub(k, koh)),
            labeled(fit_h(rec), "지금 설정 + VAE 복원", "모델이 실제로 배우는 그림"),
        ], os.path.join(OUT, base + "_전체.png"))

        # 같은 영역을 같은 크기로 키워 비교한다. NEAREST 라 실제 픽셀이 그대로 보인다
        x, y = busiest_window(cur)
        l, t, _, _ = crop_rect(p)
        cx0, cy0 = (x + l) / p["scale"], (y + t) / p["scale"]  # 원본 좌표
        cs = WINDOW / p["scale"]

        def grab(img, x0, y0, side):
            return img.crop((round(x0), round(y0), round(x0 + side), round(y0 + side))).resize((DETAIL, DETAIL), Image.NEAREST)

        kl, kt, _, _ = crop_rect(k)
        row([
            labeled(grab(orig, cx0, cy0, cs), "원본", f"이 영역 {round(cs)}px"),
            labeled(grab(cur, x, y, WINDOW), "지금 설정", f"이 영역 {WINDOW}px"),
            labeled(grab(koh, cx0 * k["scale"] - kl, cy0 * k["scale"] - kt, cs * k["scale"]), "kohya 방식", f"이 영역 {round(cs * k['scale'])}px"),
            labeled(grab(rec, x, y, WINDOW), "지금 설정 + VAE 복원", f"이 영역 {WINDOW}px"),
        ], os.path.join(OUT, base + "_세부.png"))

        line = (f"{n:02d} {label} {name}: 원본 {it['w']}x{it['h']} / 지금 {p['reso'][0]}x{p['reso'][1]} 배율 {p['scale']:.3f} 잘림 {p['crop'] * 100:.1f}%"
                f" / kohya {k['reso'][0]}x{k['reso'][1]} 배율 {k['scale']:.3f} 잘림 {k['crop'] * 100:.1f}%")
        lines.append(line)
        print(f"{line} ({time.time() - t0:.0f}s)", flush=True)

    with open(os.path.join(OUT, "요약.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("완료", OUT, flush=True)


if __name__ == "__main__":
    main()
