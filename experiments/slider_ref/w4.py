import json, math
R = json.load(open("w1.json"))
names = list(R)
print("블록별 절대 |dW| (q,k,v,o 제곱합의 제곱근)")
print("blk " + " ".join(f"{n[:7]:>7s}" for n in names) + "   |W|(o)")
for b in range(0, 42, 1):
    row = []
    for n in names:
        m = R[n]["mods"]; xs = [m[f"{b}.{t}"]["e2"] for t in "qkvo" if f"{b}.{t}" in m]
        row.append(f"{math.sqrt(sum(xs)):7.3f}" if xs else "      -")
    m = R["Hips"]["mods"][f"{b}.o"]
    print(f"{b:3d} " + " ".join(row) + f"   {math.sqrt(m['e2'])/m['rel']:7.1f}")
print()
for n in names:
    m = R[n]["mods"]; es = sorted((math.sqrt(v["e2"]), k) for k, v in m.items())
    print(f"{n:8s} 가장 작은 모듈 {[(k, round(e, 3)) for e, k in es[:4]]}  가장 큰 {[(k, round(e, 3)) for e, k in es[-3:]]}")
print()
print("종류별 블록 구간 |dW| 몫(%)  q/k/v/o × [0-13, 14-27, 28-41]")
for n in names:
    m = R[n]["mods"]; tot = sum(v["e2"] for v in m.values())
    s = []
    for t in "qkvo":
        s.append("/".join(f"{sum(v['e2'] for k, v in m.items() if k.endswith('.'+t) and a <= int(k.split('.')[0]) < b)/tot*100:4.1f}" for a, b in [(0, 14), (14, 28), (28, 42)]))
    print(f"{n:8s} " + "   ".join(f"{t}:{x}" for t, x in zip("qkvo", s)))
print()
print("모듈별 특이값 분포(평균, 가장 큰 것 = 1)")
for n in names:
    m = R[n]["mods"]; r = next(iter(m.values()))["r"]
    avg = [sum(v["sv"][i] / v["sv"][0] for v in m.values()) / len(m) for i in range(r)]
    print(f"{n:8s} " + " ".join(f"{x:.2f}" for x in avg))
