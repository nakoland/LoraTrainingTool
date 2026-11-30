import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
H = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(H, sys.argv[1] if len(sys.argv) > 1 else "f7.json")))
REF = json.load(open(os.path.join(H, "f5.json")))
for n in ("Thighs2", "Hips", "fiz"):
    R.setdefault(n + " (참고)" if n != "fiz" else "fiz 최종(20ep)", REF[n])
MS = ["0.25", "0.5", "1.0", "2.0"]
P = ("full", "cowboy")
print("== 배율별 홀수% / 짝수% / ±코사인 (사람 그림 2개 × σ 3개 평균) ==")
print(f"{'name':16s} " + " | ".join(f"m={m:<4s} odd  even  anti" for m in MS))
for n, d in R.items():
    row = []
    for m in MS:
        xs = [v[m] for k, v in d.items() if k.split("@")[0] in P]
        a = lambda k: sum(x[k] for x in xs) / len(xs)
        row.append(f"     {a('odd')*100:5.2f} {a('even')*100:5.2f} {a('anti'):5.2f}")
    print(f"{n:16s} " + " | ".join(row))
print()
print("== σ 별 홀수% (m=1): 전신 0.95/0.8/0.4 · 자동차÷사람(홀수, 평균) ==")
for n, d in R.items():
    per = sum(v["1.0"]["odd"] for k, v in d.items() if k.split("@")[0] in P) / 6
    car = [v["1.0"]["odd"] for k, v in d.items() if k.startswith("car@")]
    print(f"{n:16s} " + " / ".join(f"{d[f'full@{s}']['1.0']['odd']*100:5.2f}" for s in ("0.95", "0.8", "0.4")) + (f"   car/person {sum(car)/len(car)/per:.2f}" if car else ""))
print()
print("== 홀수 성분 위치 (m=1, 세로 4구간 %, top10) ==")
for key in ("full@0.95", "full@0.8", "cowboy@0.8"):
    print(key)
    for n, d in R.items():
        ob, ot = d[key]["1.0"]["odd_bands"]; eb, et = d[key]["1.0"]["even_bands"]
        print(f"  {n:16s} odd " + " ".join(f"{x*100:5.1f}" for x in ob) + f" top10 {ot:.2f} | even " + " ".join(f"{x*100:5.1f}" for x in eb) + f" top10 {et:.2f}")
