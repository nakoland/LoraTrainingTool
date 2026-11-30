import json, math
R = json.load(open("w1.json"))
GROUPS = [(0, 8), (8, 16), (16, 24), (24, 34), (34, 42)]
def stat(name):
    m = R[name]["mods"]; tot = sum(v["e2"] for v in m.values())
    g = [sum(v["e2"] for k, v in m.items() if a <= int(k.split(".")[0]) < b) / tot * 100 for a, b in GROUPS]
    t = [sum(v["e2"] for k, v in m.items() if k.endswith("." + x)) / tot * 100 for x in "qkvo"]
    top1 = sum(v["sv"][0] ** 2 for v in m.values()) / tot * 100
    r = next(iter(m.values()))["r"]
    top4 = sum(sum(x * x for x in v["sv"][:4]) for v in m.values()) / tot * 100
    srank = sum(v["e2"] / v["sv"][0] ** 2 for v in m.values()) / len(m)
    dn = sum(v["dn_mean"] for v in m.values()) / len(m)
    dstd = sum(v["dn_std"] for v in m.values()) / len(m)
    un = sum(v["un_mean"] for v in m.values()) / len(m)
    off = sum(v["d_off"] for v in m.values()) / len(m)
    cosW = sum(v["cosW"] for v in m.values()) / len(m)
    acw = sum(abs(v["cosW"]) for v in m.values()) / len(m)
    return g, t, top1, top4, srank, dn, dstd, un, off, cosW, acw, math.sqrt(tot), r
print("name       |dW|  r  blocks 0-7  8-15 16-23 24-33 34-41 |  q    k    v    o  | top1 top4 srank | Drow  ±    Ucol  Doff   cosW  |cosW|")
for n in R:
    g, t, top1, top4, sr, dn, dstd, un, off, cw, acw, tot, r = stat(n)
    print(f"{n:9s} {tot:5.2f} {r:2d}  " + " ".join(f"{x:5.1f}" for x in g) + "       | " + " ".join(f"{x:4.1f}" for x in t) + f" | {top1:4.1f} {top4:4.1f} {sr:5.2f} | {dn:.3f} {dstd:.3f} {un:.4f} {off:.4f} {cw:+.4f} {acw:.4f}")
print()
print("블록별 상대 변화 |dW|/|W| % (q,k,v,o 평균)")
hdr = "blk " + " ".join(f"{n[:7]:>7s}" for n in R)
print(hdr)
for b in range(42):
    row = []
    for n in R:
        m = R[n]["mods"]; xs = [m[f"{b}.{t}"]["rel"] for t in "qkvo" if f"{b}.{t}" in m]
        row.append(f"{sum(xs)/len(xs)*100:7.3f}" if xs else "      -")
    print(f"{b:3d} " + " ".join(row))
print()
for n in R:
    if R[n]["other"]:
        tot = sum(v["e2"] for v in R[n]["mods"].values())
        print(n, "other modules:")
        o = R[n]["other"]
        if len(o) > 20:
            import re, collections
            c = collections.Counter()
            for k, v in o.items(): c[re.sub(r"\d+", "N", k)] += v
            for k, v in c.items(): print(f"   {k:60s} |dW| {math.sqrt(v):.3f}")
        else:
            for k, v in o.items(): print(f"   {k:60s} |dW| {math.sqrt(v):.3f}")
