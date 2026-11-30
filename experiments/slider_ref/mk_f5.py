# f3.py 를 바탕으로: 배율별 대칭성(±m), 홀수·짝수 성분의 작용 위치, q·k / v·o 만 남긴 변형
import io, os
H = os.path.dirname(os.path.abspath(__file__))
s = io.open(H + "/f3.py", encoding="utf-8").read()
head, tail = s.split("res = {}\n", 1)


def rep(a, b):
    global head
    assert head.count(a) == 1, (head.count(a), a[:70]); head = head.replace(a, b)


rep('def set_lora(path):', 'def set_lora(path, keep=None):')
rep('        if nm not in hooks:\n            continue\n', '        if nm not in hooks:\n            continue\n        if keep and not any(nm.endswith("_proj_" + t) for t in keep):\n            continue\n')
rep('SIGMAS = [0.95, 0.8, 0.4]', 'SIGMAS = [0.95, 0.8, 0.4]\nMS = [0.125, 0.25, 0.5, 1.0, 2.0]')
new_tail = '''res = {}
g = torch.Generator(device="cpu").manual_seed(7)
eps = {pn: torch.randn((1, dit.latent_channels, h, w), generator=g, dtype=torch.float32).to(dev) for pn in PROMPTS}
VARIANTS = [("Thighs2", "Thighs2", None), ("Hips", "Hips", None), ("Weight", "Weight", None), ("tg_A-05", "tg_A-05", None), ("gap2", "gap2", None),
            ("fiz", "fiz", None), ("fiz[vo]", "fiz", "vo"), ("fiz[qk]", "fiz", "qk"), ("aitool", "aitool", None), ("aitool[vo]", "aitool", "vo"), ("fiz3", "fiz3", None),
            ("Thighs2[vo]", "Thighs2", "vo"), ("Thighs2[qk]", "Thighs2", "qk")]


def bands(t):
    e = t.pow(2).sum(1)[0]; tot = float(e.sum())
    flat = e.flatten().sort(descending=True).values
    return [round(float(e[i * h // 4:(i + 1) * h // 4].sum() / tot), 3) for i in range(4)], round(float(flat[: len(flat) // 10].sum() / tot), 3)


for vn, ln, keep in VARIANTS:
    n = set_lora(LORAS[ln], keep); R = {}
    for pn in ("full", "cowboy"):
        pos, pm = emb(PROMPTS[pn]); x0 = x0s[pn].to(dev)
        for s in SIGMAS:
            xt = (1 - s) * x0 + s * eps[pn]
            set_mult(0.0); v0 = vel(xt, s, pos, pm)
            r = {}
            for m in MS:
                set_mult(m); dp = vel(xt, s, pos, pm) - v0
                set_mult(-m); dn = vel(xt, s, pos, pm) - v0
                odd, even = (dp - dn) / 2, (dp + dn) / 2
                r[str(m)] = dict(rel=float(dp.norm() / v0.norm()), anti=cos(dp, -dn), odd=float(odd.norm() / v0.norm()), even=float(even.norm() / v0.norm()),
                                 odd_bands=bands(odd), even_bands=bands(even))
            R[f"{pn}@{s}"] = r
    res[vn] = R
    json.dump(res, open(os.path.join(HERE, "f5.json"), "w"))
    print(f"{vn} mods {n} done {time.time()-t0:.0f}s", flush=True)
'''
io.open(H + "/f5.py", "w", encoding="utf-8", newline="").write(head + new_tail)
print("ok")
