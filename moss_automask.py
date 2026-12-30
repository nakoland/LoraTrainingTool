# 마스크 자동 만들기 작업 프로세스: SAM 3.1(Meta, 말로 찾기)만 쓴다(2026-12-18, 사람 찾기 CPU 모델은 뺐다).
# Fizgig 의 fizgig.sam3(ComfyUI 이식, GPL-3.0)를 Fizgig venv 파이썬으로 불러 쓴다(복사하지 않음).
# 표준 입력: JSON 한 줄 {model, fizgig_src, include, exclude, expand_px, overwrite, jobs: [{image, out, existing}]} 또는 {…, one: {image, out}}
# 표준 출력: 그림마다 JSON 한 줄 {i, n, image, result: made|kept|no_person|error, msg}, 끝에 {done: true, counts}
import json
import os
import sys

import numpy as np
from PIL import Image, PngImagePlugin

from moss_masks import expand_excluded

MIN_COVER = 0.01  # 흰 곳이 이보다 적으면(찾은 것이 없음) 마스크를 만들지 않는다 → 그 그림은 전체를 배운다


HOLE_MAX = 0.002  # 이 비율(그림 넓이 대비)보다 작은 구멍만 메운다(큰 빈 곳은 진짜로 배우는 곳)
CLOSE_RATIO = 0.006  # 닫기 커널 크기 = 짧은 변 × 이 비율. 가는 틈·들쭉날쭉한 가장자리를 붙인다


def close_gaps(m):
    """학습제외 영역(bool)의 작은 빈틈을 없앤다: 닫기(가는 틈) + 안에 갇힌 작은 구멍 메우기."""
    import cv2
    h, w = m.shape
    k = max(3, int(round(min(h, w) * CLOSE_RATIO)) | 1)
    u = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    inv = (1 - u).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])).tolist())  # 가장자리에 닿은 빈 곳은 바깥
    for i in range(1, n):
        if i not in border and stats[i, cv2.CC_STAT_AREA] <= h * w * HOLE_MAX:
            u[lab == i] = 1
    return u.astype(bool)


class SamSegmenter:
    def __init__(self, path, fizgig_src, include, exclude, expand_px=0):
        sys.path.insert(0, fizgig_src)
        import torch
        from fizgig.sam3.segment import SAM3Segmenter
        cuda = torch.cuda.is_available()
        self.seg = SAM3Segmenter(path, device="cuda" if cuda else "cpu", dtype=torch.float16 if cuda else torch.float32)
        self.include, self.exclude = list(include), list(exclude)
        self.expand_px = expand_px

    def mask(self, img):
        """include 로 찾은 것의 합집합에서 exclude 로 찾은 것을 뺀다. (H, W) float 0/1."""
        arr = np.asarray(img)
        found = self.seg.masks(arr, list(dict.fromkeys(self.include + self.exclude)))
        h, w = arr.shape[:2]
        m = np.zeros((h, w), bool) if self.include else np.ones((h, w), bool)  # 학습대상을 비우면 그림 전체에서 시작
        for f in found:
            if f["prompt"] in self.include:
                m |= f["mask"]
        cut = np.zeros((h, w), bool)
        for f in found:
            if f["prompt"] in self.exclude:
                cut |= f["mask"]
        if cut.any():
            m &= ~close_gaps(cut)
        if self.expand_px:
            return expand_excluded(m.astype(np.uint8) * 255, self.expand_px).astype(np.float32) / 255
        return m.astype(np.float32)


def load_rgb(path):
    """학습(sd-scripts load_image)처럼 RGB 로. 투명한 그림은 흰 바탕에 올린다(투명 픽셀의 숨은 색 대신)."""
    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            base = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return Image.alpha_composite(base, rgba).convert("RGB")
        return im.convert("RGB")


def make_one(seg, image, out):
    m = seg.mask(load_rgb(image))
    if float(m.mean()) < MIN_COVER:
        return "no_person", f"{', '.join(seg.include or seg.exclude)} 를 빼고 남는 곳이 없습니다" if not seg.include else f"{', '.join(seg.include)} 를 찾지 못했습니다"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    info = PngImagePlugin.PngInfo()
    info.add_text("moss_auto", "1")  # 자동 마스크 표식(전체 삭제를 수동·자동으로 나누는 기준)
    Image.fromarray((m * 255).round().astype(np.uint8), "L").save(tmp, format="PNG", pnginfo=info)  # .msk 도 내용은 PNG
    os.replace(tmp, out)
    return "made", f"흰 곳 {m.mean() * 100:.0f}%"


def say(msg):
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main():
    req = json.loads(sys.stdin.readline().lstrip("﻿"))
    seg = SamSegmenter(req["model"], req["fizgig_src"], req["include"], req.get("exclude") or [], req.get("expand_px", 0))
    if req.get("one"):
        j = req["one"]
        try:
            result, msg = make_one(seg, j["image"], j["out"])
        except Exception as e:
            result, msg = "error", str(e) or type(e).__name__
        say({"done": True, "result": result, "msg": msg})
        return
    jobs = req["jobs"]
    counts = {"made": 0, "kept": 0, "no_person": 0, "error": 0}
    for i, j in enumerate(jobs, 1):
        if j.get("existing") and not req.get("overwrite"):
            result, msg = "kept", "이미 있는 마스크를 그대로 둡니다"
        else:
            try:
                result, msg = make_one(seg, j["image"], j["out"])  # out = 그림 옆 <이름>.msk(예전 마스크 폴더의 것보다 우선)
            except Exception as e:
                result, msg = "error", str(e) or type(e).__name__
        counts[result] += 1
        say({"i": i, "n": len(jobs), "image": j["image"], "result": result, "msg": msg})
    say({"done": True, "counts": counts})


if __name__ == "__main__":
    main()
