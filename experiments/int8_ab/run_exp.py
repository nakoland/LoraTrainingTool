# ConvRot INT8 vs BF16 LoRA 학습 비교 실험
#   A: bf16 DiT, seed 42      B: convrot_int8 DiT, seed 42      C: bf16 DiT, seed 1234 (학습 시드 차이 기준선)
# 학습 후 같은 프롬프트·시드로 bf16 / int8 원본 모델에서 이미지를 생성한다.
# 이미 끝난 단계(출력 파일 있음)는 건너뛰므로 중단 후 다시 실행해도 된다.
# 실행: venv\Scripts\python.exe -u my_moss\experiments\int8_ab\run_exp.py

import os
import subprocess
import sys
import threading
import time

E = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.dirname(os.path.dirname(E))  # my_moss
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import moss_ui  # noqa: E402  (주석 보존 TOML 편집 재사용)

PY = os.path.join(ROOT, "venv", "Scripts", "python.exe")
BASE_CFG = os.path.join(HERE, "moss_lora_32gb.toml")
EPOCHS = 2

RUNS = {
    "A_bf16_s42": {"seed": 42, "int8": False},
    "B_int8_s42": {"seed": 42, "int8": True},
    "C_bf16_s1234": {"seed": 1234, "int8": False},
}
# (이름, LoRA 실행 이름 또는 None, 원본을 int8 로)
GENS = [
    ("none_bf16", None, False),
    ("A_bf16", "A_bf16_s42", False),
    ("B_bf16", "B_int8_s42", False),
    ("C_bf16", "C_bf16_s1234", False),
    ("none_int8", None, True),
    ("A_int8", "A_bf16_s42", True),
    ("B_int8", "B_int8_s42", True),
]


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(E, "exp.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


class VramPeak:
    """nvidia-smi 로 GPU 전체 사용량 최대값을 잰다 (다른 프로그램 몫 포함 — 시작 전 기준값을 따로 기록)."""

    def __init__(self):
        self.peak = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout
                self.peak = max(self.peak, int(out.strip().splitlines()[0]))
            except Exception:
                pass
            self._stop.wait(2)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()


def gpu_used():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return int(out.strip().splitlines()[0])


def run(cmd, logfile):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", COLUMNS="160")
    with open(logfile, "wb") as f:
        f.write(("> " + subprocess.list2cmdline(cmd) + "\n\n").encode("utf-8"))
        f.flush()
        t0 = time.time()
        with VramPeak() as vp:
            rc = subprocess.call(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    return rc, time.time() - t0, vp.peak


def make_config(name, spec):
    lines = moss_ui.read_text(BASE_CFG).split("\n")
    sets = {
        "dataset_config": os.path.join(E, "dataset.toml").replace("\\", "/"),
        "output_dir": os.path.join(E, "out").replace("\\", "/"),
        "output_name": name,
        "logging_dir": os.path.join(E, "logs", name).replace("\\", "/"),
        "sample_prompts": None,
        "sample_every_n_epochs": None,
        "save_every_n_epochs": None,
        "max_train_epochs": EPOCHS,
        "seed": spec["seed"],
        "convrot_int8": True if spec["int8"] else None,
    }
    for k, v in sets.items():
        lines = moss_ui.toml_set(lines, None, 0, k, v)
    text = "\n".join(lines)
    moss_ui.validate_toml(text)
    path = os.path.join(E, f"cfg_{name}.toml")
    moss_ui.write_text_atomic(path, text)
    return path


def main():
    os.makedirs(os.path.join(E, "out"), exist_ok=True)
    os.makedirs(os.path.join(E, "runlogs"), exist_ok=True)
    cfg0 = moss_ui.flatten_config(moss_ui.tomllib.loads(moss_ui.read_text(BASE_CFG)))
    log(f"start. GPU used before: {gpu_used()} MiB")

    for name, spec in RUNS.items():
        out = os.path.join(E, "out", name + ".safetensors")
        if os.path.exists(out):
            log(f"skip train {name} (exists)")
            continue
        cfg = make_config(name, spec)
        cmd = [PY, "-m", "accelerate.commands.launch", "--num_cpu_threads_per_process", "1", "--num_processes", "1",
               "--num_machines", "1", "--mixed_precision", "bf16", "--dynamo_backend", "no",
               "moss_image_train_network.py", "--config_file", cfg]
        log(f"train {name} ...")
        base = gpu_used()
        rc, dt, peak = run(cmd, os.path.join(E, "runlogs", f"train_{name}.log"))
        log(f"train {name} rc={rc} wall={dt:.0f}s gpu_peak={peak} MiB (base {base})")
        if rc != 0:
            log("training failed — stop")
            return 1

    for gname, lora, int8 in GENS:
        outdir = os.path.join(E, "gen", gname)
        if os.path.isdir(outdir) and len([f for f in os.listdir(outdir) if f.endswith(".png")]) >= 8:
            log(f"skip gen {gname} (exists)")
            continue
        cmd = [PY, "moss_image_minimal_inference.py",
               "--dit", cfg0["pretrained_model_name_or_path"], "--text_encoder", cfg0["text_encoder"], "--vae", cfg0["vae"],
               "--tokenizer_cache_dir", cfg0["tokenizer_cache_dir"],
               "--from_file", os.path.join(E, "eval_prompts.txt"), "--save_path", outdir]
        if lora:
            cmd += ["--lora_weight", os.path.join(E, "out", lora + ".safetensors"), "--lora_multiplier", "1.0"]
        if int8:
            cmd += ["--convrot_int8"]
        log(f"gen {gname} ...")
        rc, dt, peak = run(cmd, os.path.join(E, "runlogs", f"gen_{gname}.log"))
        log(f"gen {gname} rc={rc} wall={dt:.0f}s gpu_peak={peak} MiB")
        if rc != 0:
            log("generation failed — stop")
            return 1
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
