import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
R = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "f1.json")))
SIG = ["0.95", "0.8", "0.6", "0.4", "0.2"]
names = list(R)


def avg(n, key, prompts=("full", "cowboy"), sig=SIG):
    xs = [R[n][f"{p}@{s}"][key] for p in prompts for s in sig]
    return sum(xs) / len(xs)


print("== 사람 그림 2개 평균 (σ 5개) ==")
print(f"{'name':9s} rel%   anti  lin2  ratio2 ratio.5 ratio-2 even/odd top10 lowfreq | car rel%  car/person | uncond rel% cos")
for n in names:
    car = avg(n, "rel", ("car",))
    per = avg(n, "rel")
    print(f"{n:9s} {per*100:5.2f} {avg(n,'anti'):6.3f} {avg(n,'lin2'):5.3f} {avg(n,'ratio2'):6.2f} {avg(n,'ratio05'):6.2f} {avg(n,'ratio_m2'):7.2f} {avg(n,'even'):7.3f} {avg(n,'top10'):6.3f} {avg(n,'lowfreq'):6.3f} |"
          f" {car*100:6.2f}   {car/per:6.2f}    | {avg(n,'uncond_rel')*100:6.2f} {avg(n,'uncond_cos'):5.2f}")
print()
print("== σ 별 상대 크기 rel% (full) ==")
print(f"{'name':9s} " + " ".join(f"{s:>7s}" for s in SIG))
for n in names:
    print(f"{n:9s} " + " ".join(f"{R[n][f'full@{s}']['rel']*100:7.2f}" for s in SIG))
print()
print("== σ 별 대칭(anti) / 2배 비례(ratio2) (full) ==")
for n in names:
    print(f"{n:9s} anti " + " ".join(f"{R[n][f'full@{s}']['anti']:6.3f}" for s in SIG) + "  ratio2 " + " ".join(f"{R[n][f'full@{s}']['ratio2']:5.2f}" for s in SIG))
print()
print("== 작용 위치: 세로 4구간 에너지 몫 (full@0.8 / cowboy@0.8), top10, lowfreq ==")
for n in names:
    a, b = R[n]["full@0.8"], R[n]["cowboy@0.8"]
    print(f"{n:9s} full " + " ".join(f"{x*100:5.1f}" for x in a["bands"]) + f"  top10 {a['top10']:.2f} low {a['lowfreq']:.2f} | cowboy " + " ".join(f"{x*100:5.1f}" for x in b["bands"]) + f"  top10 {b['top10']:.2f} low {b['lowfreq']:.2f}")
print()
print("== 활성값 분해 (full): 그림 토큰 몫, 그림 토큰 중 '모든 토큰 공통(상수)' 몫, 글 토큰 상수 몫, 층 출력 대비 크기 ==")
for n in names:
    for s in ("0.8", "0.4"):
        a = R[n][f"full@{s}"].get("act")
        if not a: continue
        print(f"{n:9s} σ{s} img_share {a['img_share']:.3f} img_const {a['img_const']:.3f} txt_const {a['txt_const']:.3f} rel_out {a['rel_out']*100:6.2f}%  per type rel% " +
              " ".join(f"{t}:{a['per_type'][t]*100:5.2f}" for t in "qkvo") + "  const " + " ".join(f"{t}:{a['per_type_const'][t]:.2f}" for t in "qkvo"))
print()
if "--maps" in sys.argv:
    for n in names:
        for key in ("full@0.8",):
            print(n, key, "에너지 지도(8×6, 천분율)")
            for row in R[n][key]["map"]:
                print("   " + " ".join(f"{v:5.0f}" for v in row))
