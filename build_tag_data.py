# HWtagger(O:/Ai/training/tool/HWtagger, GPL-3.0)의 태그 자료를 프롬프트 태그 편집기용으로 줄여 my_moss/tagdata/ 에 쓴다 (2026-11-12).
# HWtagger 의 venv 파이썬으로, HWtagger 폴더에서 실행한다(색 분류는 HWtagger 의 tag_categories 코드를 그대로 쓴다):
#   cd O:/Ai/training/tool/HWtagger
#   venv/Scripts/python.exe O:/Ai/training/tool/sd-scripts-moss/my_moss/build_tag_data.py
# 만드는 파일:
#   tags.json  : 태그 목록 [이름(밑줄 → 띄어쓰기, HWtagger csv_get_type 과 같은 규칙), 횟수, 종류(0 일반·1 작가·3 작품·4 캐릭터·5 메타), 별칭들] 횟수순
#   colors.json: 분류 색 {분류: [r,g,b]} 과 {태그: 분류} (HWtagger make_tag_colors_dict 의 TAG2COLOR_CATEGORY)
#   help.json  : {태그: {"s": 한국어 요약, "r": 관련 태그}} — tag_wiki_summary_overrides 의 summary_ko 우선, 없으면 tag_wiki_ko_manual 첫 문단
# 다국어 위키 전체(sqlite 140MB)는 넣지 않는다.
import csv
import json
import os
import re
import sys

HW = os.getcwd()
sys.path.insert(0, HW)
from resources import tag_categories as tc  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tagdata")
os.makedirs(OUT, exist_ok=True)
tc.tag_categories_init()
KAOMOJI = set(getattr(tc, "KAOMOJI", []) or [])


def name(t):
    t = t.strip()
    return (t.replace("_", " ") if len(t) > 3 and t not in KAOMOJI else t).lower()


rows = []
with open(os.path.join(HW, "resources", "danbooru_tags.csv"), newline="", encoding="utf-8") as f:
    for r in csv.reader(f):
        if len(r) < 3:
            continue
        try:
            cnt, typ = int(r[2]), int(r[1])
        except ValueError:
            continue
        aliases = [name(a) for a in r[3].split(",") if a.strip()] if len(r) > 3 else []
        rows.append([name(r[0]), cnt, typ, aliases])
rows.sort(key=lambda x: -x[1])
with open(os.path.join(OUT, "tags.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump({"source": "HWtagger resources/danbooru_tags.csv", "tags": rows}, f, ensure_ascii=False, separators=(",", ":"))

with open(os.path.join(OUT, "colors.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump({"source": "HWtagger resources/tag_categories (make_tag_colors_dict)",
               "cats": {k: list(v) for k, v in tc.COLOR_CATEGORIES.items()},
               "tag2cat": dict(tc.TAG2COLOR_CATEGORY)}, f, ensure_ascii=False, separators=(",", ":"))

LINK = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]*))?\]\]")


def plain(text):
    def rep(m):
        label = m.group(2)
        return label if label else m.group(1)
    t = LINK.sub(rep, text)
    t = re.sub(r"\[/?[biu]\]|'''|''", "", t)
    return re.sub(r"[ \t]+", " ", t).strip()


helpd = {}
with open(os.path.join(HW, "resources", "tag_wiki_ko_manual.json"), encoding="utf-8") as f:
    manual = json.load(f)
for tag, body in manual.items():
    paras = [p.strip() for p in str(body).split("\n\n") if p.strip()]
    if not paras:
        continue
    related = []
    for m in LINK.finditer(body):
        r = name(m.group(1))
        if r not in related and r != name(tag):
            related.append(r)
    helpd[name(tag)] = {"s": plain(paras[0])[:400], "r": related[:8]}
with open(os.path.join(HW, "resources", "tag_wiki_summary_overrides.json"), encoding="utf-8") as f:
    over = json.load(f)
for tag, v in over.items():
    if isinstance(v, dict) and v.get("summary_ko"):
        helpd[name(tag)] = {"s": v["summary_ko"], "r": [name(x) for x in v.get("related_tags", [])][:8]}
with open(os.path.join(OUT, "help.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump({"source": "HWtagger tag_wiki_summary_overrides.json + tag_wiki_ko_manual.json", "help": helpd}, f, ensure_ascii=False, separators=(",", ":"))

print(f"tags {len(rows)}, colored {len(tc.TAG2COLOR_CATEGORY)}, help {len(helpd)} -> {OUT}")
