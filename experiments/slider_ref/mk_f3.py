import io, os
H = os.path.dirname(os.path.abspath(__file__))
s = io.open(H + "/f1.py", encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)
rep('"--attn_mode", "flash"]', '"--attn_mode", "torch"]')
rep('print(f"dit ok {time.time()-t0:.0f}s dtype {dit.dtype}", flush=True)',
    'dit._apply(lambda t: t.float() if t.is_floating_point() else t)\nprint(f"dit ok {time.time()-t0:.0f}s dtype {dit.dtype}", flush=True)')
rep('hooks[nm].ad = (d.to(dev, torch.bfloat16), u.to(dev, torch.bfloat16), a / r); n += 1', 'hooks[nm].ad = (d.to(dev, torch.float32), u.to(dev, torch.float32), a / r); n += 1')
rep('SIGMAS = [0.95, 0.8, 0.6, 0.4, 0.2]', 'SIGMAS = [0.95, 0.8, 0.4]')
rep('MULTS = [-2.0, -1.0, 0.5, 1.0, 2.0]', 'MULTS = [-2.0, -1.0, 0.5, 1.0, 2.0, 4.0]')
rep('CAP["on"] = (pn == "full" and s in (0.8, 0.4))', 'CAP["on"] = (pn == "full" and s == 0.8)')
rep('ratio05=float(d[0.5].norm() / d[1.0].norm())', 'ratio4=float(d[4.0].norm() / d[1.0].norm()), lin4=cos(d[1.0], d[4.0]), ratio05=float(d[0.5].norm() / d[1.0].norm())')
rep('"f1.json"', '"f3.json"')
io.open(H + "/f3.py", "w", encoding="utf-8", newline="").write(s)
print("ok")
