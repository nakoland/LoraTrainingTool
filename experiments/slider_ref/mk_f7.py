# f5.py 를 바탕으로 새로 학습한 LoRA 를 같은 조건으로 잰다: python mk_f7.py 이름=경로 ... → f7.py
import io, os, sys
H = os.path.dirname(os.path.abspath(__file__))
s = io.open(H + "/f5.py", encoding="utf-8").read()


def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)


items = [a.split("=", 1) for a in sys.argv[1:]]
start = s.index("VARIANTS = [")
end = s.index("]\n", s.index('("Thighs2[qk]"')) + 2
s = s[:start] + "LORAS.update(" + repr(dict(items)) + ")\nVARIANTS = " + repr([(n, n, None) for n, _ in items]) + "\n" + s[end:]
rep('for pn in ("full", "cowboy"):', 'for pn in ("full", "cowboy", "car"):')
rep('"f5.json"', '"f7.json"')
io.open(H + "/f7.py", "w", encoding="utf-8", newline="").write(s)
print("ok")
