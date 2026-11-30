import json, struct, sys, collections, re
D = "D:/AI/#shared/models/lora/moss/"
names = ["BreastsMoss-v2-join-T5T-T4bE", "Thighs_SldierMoss2-held-remap15", "Abs_SldierMoss-held400-noop3-wpA", "Hips_SliderMoss-held",
         "Waist_SldierMoss-held-dark-clean-x2", "WeightMoss-W3-ema", "moss261116_fiz", "moss261116_fiz3", "moss261116_4Rgap"]
for n in names:
    with open(D + n + ".safetensors", "rb") as f:
        L = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(L))
    meta = h.pop("__metadata__", {})
    print("=====", n, "keys", len(h))
    print(" meta:", {k: (v[:200] if isinstance(v, str) else v) for k, v in list(meta.items())[:40]})
    dt = collections.Counter(v["dtype"] for v in h.values())
    print(" dtypes:", dict(dt))
    # key patterns
    pat = collections.Counter()
    shapes = collections.defaultdict(collections.Counter)
    for k, v in h.items():
        p = re.sub(r"\d+", "N", k)
        pat[p] += 1
        shapes[p][tuple(v["shape"])] += 1
    for p, c in sorted(pat.items()):
        print("  ", c, p, dict(shapes[p]))
