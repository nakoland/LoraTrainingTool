import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
R = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "f5.json")))
MS = ["0.125", "0.25", "0.5", "1.0", "2.0"]
print("== 배율별: 홀수(부호 따라 뒤집히는) 성분 % / 짝수(부호와 무관한) 성분 % / 대칭 anti  (사람 그림 2개 × σ 3개 평균) ==")
print(f"{'name':12s} " + " | ".join(f"m={m:<5s} odd  even anti" for m in MS))
for n, d in R.items():
    row = []
    for m in MS:
        xs = [v[m] for v in d.values()]
        a = lambda k: sum(x[k] for x in xs) / len(xs)
        row.append(f"      {a('odd')*100:5.2f} {a('even')*100:5.2f} {a('anti'):5.2f}")
    print(f"{n:12s} " + " | ".join(row))
print()
print("== σ 별 (m=1): odd% / even% ==")
for n, d in R.items():
    print(f"{n:12s} " + "  ".join(f"{k}: {v['1.0']['odd']*100:5.2f}/{v['1.0']['even']*100:5.2f}" for k, v in d.items()))
print()
print("== 작용 위치(m=1): 홀수 성분과 짝수 성분의 세로 4구간 몫, top10 ==")
for key in ("full@0.8", "cowboy@0.8", "full@0.95"):
    print(key)
    for n, d in R.items():
        v = d[key]["1.0"]
        ob, ot = v["odd_bands"]; eb, et = v["even_bands"]
        print(f"  {n:12s} odd " + " ".join(f"{x*100:5.1f}" for x in ob) + f" top10 {ot:.2f} | even " + " ".join(f"{x*100:5.1f}" for x in eb) + f" top10 {et:.2f}")
