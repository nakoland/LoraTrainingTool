# 슬라이더 최적값 찾기 실험 드라이버 (2026-11-09).
# queue.json 의 항목을 차례로: 프로필 만들기 → 학습 → 에포크별 체크포인트 평가(eval_lora.py) → 완료 표시.
# 다시 실행하면 끝난 단계는 건너뛴다. 실행 중에도 queue.json 에 항목을 더하면 다음 차례에 읽는다.
# 실행: venv\Scripts\python.exe -u my_moss\experiments\slider_noise\campaign.py
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
MY = os.path.abspath(os.path.join(HERE, "..", ".."))
ROOT = os.path.dirname(MY)
sys.path.insert(0, MY)
import moss_ui  # noqa: E402

PY = os.path.join(ROOT, "venv", "Scripts", "python.exe")
CAMP = os.path.join(HERE, "campaign")
QUEUE = os.path.join(HERE, "queue.json")
EVAL_OUT = os.path.join(CAMP, "eval")
OUT_DIR = os.path.join(MY, "output", "exp").replace("\\", "/")
BASE = "moss261109_thigh_gap2"
PROMPTS = (
    "1girl, solo, brown hair, twintails, white bikini, arms up, standing, cowboy shot, 1980s anime, retro style, simple white background --w 896 --h 1152 --s 30 --d 1\n"
    "1girl, solo, short black hair, white bikini, standing, full body, 1980s anime, retro style, simple white background --w 896 --h 1152 --s 30 --d 2\n"
)
# 모든 실험의 공통 기준(학습 길이는 항목마다)
DEFAULTS = {"save_every_n_epochs": 1, "sample_every_n_epochs": 100, "slider_sample_multipliers": "-1,1,2",
            "output_dir": OUT_DIR, "max_train_epochs": 5}


def log(msg):
    line = time.strftime("%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(CAMP, "campaign.log"), "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def load_queue():
    with open(QUEUE, encoding="utf-8") as fh:
        return json.load(fh)


def save_queue(q):
    tmp = QUEUE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(q, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, QUEUE)


def make_profile(name, changes):
    src = os.path.join(MY, "profiles", BASE)
    dst = os.path.join(MY, "profiles", "exp", name)
    os.makedirs(dst, exist_ok=True)
    cfg_p, ds_p, pr_p = (os.path.join(dst, f"{name}{s}") for s in (".toml", "_dataset.toml", "_prompts.txt"))
    shutil.copy2(os.path.join(src, f"{BASE}_dataset.toml"), ds_p)
    with open(pr_p, "w", encoding="utf-8") as fh:
        fh.write(PROMPTS)
    with open(os.path.join(src, f"{BASE}.toml"), encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    vals = {"output_name": name, "dataset_config": ds_p.replace("\\", "/"), "sample_prompts": pr_p.replace("\\", "/"), **DEFAULTS, **changes}
    for k, v in vals.items():
        lines = moss_ui.toml_set(lines, None, 0, k, v)
    text = "\n".join(lines)
    tomllib.loads(text)
    moss_ui.write_text_atomic(cfg_p, text)
    return cfg_p, moss_ui.flatten_config(tomllib.loads(text))


def train(name, cfg_p):
    final = os.path.join(OUT_DIR, f"{name}.safetensors")
    if os.path.exists(final):
        log(f"{name}: 학습 결과가 이미 있어 건너뜀")
        return True
    os.makedirs(os.path.join(CAMP, "logs"), exist_ok=True)
    cmd = moss_ui.build_command(cfg_p, "")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", COLUMNS="160",
               TRITON_CACHE_AUTOTUNING="1")
    t = time.time()
    with open(os.path.join(CAMP, "logs", f"{name}.log"), "w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env)
    log(f"{name}: 학습 종료 코드 {rc}, {(time.time() - t) / 60:.0f}분")
    return rc == 0 and os.path.exists(final)


def evaluate_steps(name, steps, total_steps, weights):
    files = []
    for st in steps:
        f = os.path.join(OUT_DIR, f"{name}-step{st:08d}.safetensors")
        if st >= total_steps and not os.path.exists(f) and os.path.exists(os.path.join(OUT_DIR, f"{name}.safetensors")):
            shutil.copy2(os.path.join(OUT_DIR, f"{name}.safetensors"), f)
        if os.path.exists(f):
            files.append(f)
    return run_eval(name, files, weights)


def run_eval(name, files, weights):
    if not files:
        return False
    t = time.time()
    with open(os.path.join(CAMP, "logs", f"{name}_eval.log"), "w", encoding="utf-8") as fh:
        rc = subprocess.call([PY, "-u", os.path.join(HERE, "eval_lora.py"), "--out", EVAL_OUT, "--weights", weights, *files],
                             cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUTF8="1"))
    log(f"{name}: 평가 종료 코드 {rc}, {len(files)}개, {(time.time() - t) / 60:.0f}분")
    return rc == 0


def evaluate(name, epochs, total_epochs, weights):
    files = []
    for e in epochs:
        f = os.path.join(OUT_DIR, f"{name}.safetensors" if e >= total_epochs else f"{name}-{e:06d}.safetensors")
        if os.path.exists(f):
            # 마지막 에포크 파일은 이름에 에포크가 없으므로 비교하기 쉽게 복사본 이름을 쓴다
            if e >= total_epochs:
                g = os.path.join(OUT_DIR, f"{name}-{e:06d}.safetensors")
                if not os.path.exists(g):
                    shutil.copy2(f, g)
                f = g
            files.append(f)
    if not files:
        return False
    t = time.time()
    with open(os.path.join(CAMP, "logs", f"{name}_eval.log"), "w", encoding="utf-8") as fh:
        rc = subprocess.call([PY, "-u", os.path.join(HERE, "eval_lora.py"), "--out", EVAL_OUT, "--weights", weights, *files],
                             cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUTF8="1"))
    log(f"{name}: 평가 종료 코드 {rc}, {len(files)}개, {(time.time() - t) / 60:.0f}분")
    return rc == 0


def main():
    os.makedirs(CAMP, exist_ok=True)
    while True:
        q = load_queue()
        item = next((it for it in q if it.get("status") not in ("done", "failed", "skip")), None)
        if item is None:
            log("대기열이 비었습니다")
            return
        name = item["name"]
        weights = item.get("weights", "1,1.5,2")
        if item.get("cmd"):
            t = time.time()
            with open(os.path.join(CAMP, "logs", f"{name}.log"), "w", encoding="utf-8") as fh:
                ok = subprocess.call(item["cmd"], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUTF8="1")) == 0
            log(f"{name}: 명령 종료 {'성공' if ok else '실패'}, {(time.time() - t) / 60:.0f}분")
        elif item.get("eval_only"):
            ok = subprocess.call([PY, "-u", os.path.join(HERE, "eval_lora.py"), "--out", EVAL_OUT, "--weights", weights, *item["files"]],
                                 cwd=ROOT, env=dict(os.environ, PYTHONUTF8="1")) == 0
        else:
            cfg_p, flat = make_profile(name, item.get("changes", {}))
            total = int(flat.get("max_train_epochs", 5))
            log(f"{name}: 시작 {item.get('note', '')} {json.dumps(item.get('changes', {}), ensure_ascii=False)}")
            if item.get("eval_steps"):
                total_steps = int(item["total_steps"])
                ok = train(name, cfg_p) and evaluate_steps(name, item["eval_steps"], total_steps, weights)
            else:
                ok = train(name, cfg_p) and evaluate(name, item.get("eval_epochs", [2, 3, total]), total, weights)
        q = load_queue()
        for it in q:
            if it["name"] == name:
                it["status"] = "done" if ok else "failed"
        save_queue(q)
        log(f"{name}: {'완료' if ok else '실패'}")
        subprocess.call([PY, os.path.join(HERE, "summarize.py")], cwd=ROOT)


if __name__ == "__main__":
    main()
