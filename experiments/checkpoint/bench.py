"""Run a timed prefix of the Urumi training job in an isolated directory."""
import argparse
import csv
import ctypes as ct
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import toml

HERE = Path(__file__).resolve().parent
APP = HERE.parents[1]
PROJECT = APP.parent
PROFILE = APP / "profiles/moss261215-urumi/moss261215-urumi.toml"
MIB = 2**20


def check_comfy():
    if os.getenv("MOSS_BENCH_CHECK_COMFY") != "1":
        return
    with urllib.request.urlopen("http://127.0.0.1:8188/prompt", timeout=3) as resp:
        if json.load(resp)["exec_info"]["queue_remaining"]:
            print("ComfyUI busy, ending benchmark", flush=True)
            raise SystemExit(13)


class ProcessMemory:
    """WDDM process counters for the local adapter."""
    def __init__(self):
        self.dll = ct.WinDLL("pdh")
        self.query = ct.c_void_p()
        self.counters = []
        if self.dll.PdhOpenQueryW(None, 0, ct.byref(self.query)):
            raise OSError("PdhOpenQueryW")
        buf = ct.create_unicode_buffer(65536)
        size = ct.c_uint32(len(buf))
        wild = rf"\GPU Process Memory(pid_{os.getpid()}_*)\Dedicated Usage"
        if self.dll.PdhExpandWildCardPathW(None, wild, buf, ct.byref(size), 0):
            raise OSError(wild)
        paths = [v for v in buf[:size.value].split("\0") if v]
        if not paths:
            raise OSError(wild)
        for p in paths:
            for name in ("Dedicated Usage", "Shared Usage"):
                h = ct.c_void_p()
                if self.dll.PdhAddEnglishCounterW(self.query, p.rsplit("\\", 1)[0] + "\\" + name, 0, ct.byref(h)):
                    raise OSError(p)
                self.counters.append(h)

    def read(self):
        values = [0, 0]
        if self.dll.PdhCollectQueryData(self.query):
            return None, None
        for i, h in enumerate(self.counters):
            val = (ct.c_longlong * 2)()
            if self.dll.PdhGetFormattedCounterValue(h, 0x400, None, ct.byref(val)):
                return None, None
            values[i % 2] += val[1]
        return tuple(round(x / MIB, 2) for x in values)


def worker(cfg, dest, steps, full):
    sys.path.insert(0, str(APP))
    import moss_train as mt
    import torch
    sys.argv = ["moss_train.py", "--config_file", str(cfg)]
    parser = mt.base.setup_parser()
    mt.moss_slider.add_slider_arguments(parser)
    mt.moss_extras.add_extra_arguments(parser)
    mt.moss_dop.add_arguments(parser)
    parser.add_argument("--lokr_factor", type=int)
    args = parser.parse_args()
    mt.base.args_util.verify_command_line_training_args(args)
    args = mt.base.args_util.read_config_from_file(args, parser)
    args.attn_mode = args.attn_mode or "flash"
    mt.moss_dop.CACHE_ROOT = str(cfg.parent)
    mt.prepare_lokr(args)
    mt.moss_extras.prepare_args(args)
    mt.moss_dop.prepare_args(args)
    method = dest.stem.split("-")[0]
    f = dest.open("x", encoding="utf8", newline="")
    out = csv.writer(f)
    out.writerow("step,seconds,loss,dop,width,height,caption,alloc_MiB,reserved_MiB,free_MiB,dedicated_MiB,shared_MiB,inactive_MiB,retries,offloaded_MiB,text_tokens".split(","))
    class Timed(mt.ExtrasTrainer):
        last = None
        prev_dop = 0
        copy = None
        saved = None

        def prepare_unet_with_accelerator(self, *a, **kw):
            check_comfy()
            return super().prepare_unet_with_accelerator(*a, **kw)

        def on_step_start(self, *a, **kw):
            if self.last is None:
                torch.cuda.synchronize()
                try:
                    self.mem = ProcessMemory()
                except OSError as exc:
                    print("PDH unavailable", exc, flush=True)
                    self.mem = None
                if method == "async":
                    import policies
                    self.copy = policies.ActivationCopy()
                self.first = self.last = time.perf_counter()
            batch = a[5]
            self.h, self.w = batch["latents"].shape[-2:]
            self.tokens = batch["text_encoder_outputs_list"][0].shape[1]
            self.cap = hashlib.sha256(batch["captions"][0].encode()).hexdigest()[:16]
            return super().on_step_start(*a, **kw)

        def process_batch(self, *a, **kw):
            if self.copy:
                self.copy.bytes = 0
                with torch.autograd.graph.saved_tensors_hooks(self.copy.pack, self.copy.unpack):
                    loss = super().process_batch(*a, **kw)
            else:
                loss = super().process_batch(*a, **kw)
            self.loss = loss.detach()
            return loss

        def _save_model(self, **kw):
            begin = time.perf_counter()
            result = super()._save_model(**kw)
            self.saved = time.perf_counter() - begin
            self.weight_bytes = (Path(args.output_dir) / kw["ckpt_name"]).stat().st_size
            print("epoch save seconds", self.saved, flush=True)
            return result

        def sample_images(self, accelerator, args, epoch, global_step, *a, **kw):
            if epoch is not None:
                check_comfy()
                begin = time.perf_counter()
                super().sample_images(accelerator, args, epoch, global_step, *a, **kw)
                if epoch:
                    torch.cuda.synchronize()
                    end = time.perf_counter()
                    from PIL import Image
                    samples = []
                    for image in Path(args.output_dir).rglob("*.png"):
                        with Image.open(image) as pil:
                            samples.append(pil.size)
                            pil.verify()
                    summary = dict(steps=global_step, save_s=self.saved, weight_bytes=self.weight_bytes,
                                   sample_s=end-begin, wall_from_first_batch_s=end-self.first, samples=samples)
                    dest.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf8")
                    if not self.weight_bytes or len(samples) != 2:
                        raise RuntimeError(summary)
                    raise SystemExit(0)
                torch.cuda.reset_peak_memory_stats()
                return
            torch.cuda.synchronize()
            seconds = time.perf_counter() - self.last
            stats = torch.cuda.memory_stats()
            free = torch.cuda.mem_get_info()[0]
            dedicated, shared = self.mem.read() if self.mem else (None, None)
            out.writerow([global_step, round(seconds, 5), self.loss.item(), int(self._dop_total > self.prev_dop),
                          self.w * 8, self.h * 8, self.cap,
                          *[round(x/MIB, 2) for x in (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), free)],
                          dedicated, shared, round(stats["inactive_split_bytes.all.current"]/MIB, 2), stats["num_alloc_retries"],
                          round(self.copy.bytes / MIB, 2) if self.copy else 0, self.tokens])
            f.flush()
            if not math.isfinite(self.loss.item()):
                raise FloatingPointError(global_step)
            self.prev_dop = self._dop_total
            check_comfy()
            if (global_step > 4 and seconds > 9 and (shared or 0) > 512) or (global_step > 5 and seconds > 25):
                print("slow step, stopping trial", flush=True)
                raise SystemExit(12)
            if not full and global_step >= steps:
                raise SystemExit(0)
            torch.cuda.reset_peak_memory_stats()
            self.last = time.perf_counter()

    try:
        Timed().train(args)
    finally:
        f.close()


def run(options):
    dst = HERE / options.name
    dst.mkdir(exist_ok=False)
    cfg = toml.load(str(PROFILE))
    data = toml.load(cfg["dataset"]["dataset_config"])
    subset = data["datasets"][0]["subsets"][0]
    orig = Path(subset["image_dir"])
    output = cfg["output"]
    meta = dict(vars(options), profile_sha256=hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
                dataset_sha256=hashlib.sha256(Path(cfg["dataset"]["dataset_config"]).read_bytes()).hexdigest(),
                packages={p: importlib.metadata.version(p) for p in ("torch", "flash-attn", "accelerate", "triton-windows")},
                allocator=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"], text=True))
    (dst / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    scratch = HERE / "out"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as temp:
        root = Path(temp)
        images = root / "images"
        images.mkdir()
        for pattern in ("*.png", "*.txt", "*_moss.npz", "*_moss_te.npz"):
            for p in orig.glob(pattern):
                shutil.copy2(p, images / p.name)
        subset["image_dir"] = images.as_posix()
        cfg["dataset"]["dataset_config"] = (root / "dataset.toml").as_posix()
        (root / "dataset.toml").write_text(toml.dumps(data), encoding="utf8")
        shutil.copy2(APP / ".dop_cache" / (output["output_name"] + ".pt"), root / "trial.pt")
        output.update(output_dir=(root / "output").as_posix(), output_name="trial")
        output.pop("logging_dir", None)
        if options.full:
            output["save_from_pct"] = 0
            prompts = root / "sample.txt"
            prompts.write_text("a red ceramic teapot on a table --w 1024 --h 1024 --s 30 --d 42\n"
                               "a lighthouse on a rocky coast --w 1024 --h 1024 --s 30 --d 42\n", encoding="utf8")
            output["sample_prompts"] = prompts.as_posix()
        else:
            for k in ["sample_every_n_epochs", "sample_prompts", "save_every_n_epochs"]:
                output.pop(k, None)
        env = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1", TRITON_CACHE_AUTOTUNING="1",
                   ACCELERATE_MIXED_PRECISION="bf16", PYTHONHASHSEED="0")
        env.pop("MOSS_STOP_FILE", None)
        if options.check_comfy:
            env["MOSS_BENCH_CHECK_COMFY"] = "1"
        for spec in options.cases:
            precision, n = spec.split("-")
            if precision not in ("int8", "bf16", "sac", "async", "gc"):
                raise ValueError(spec)
            cfg["memory"].update(convrot_int8=precision != "bf16", checkpointing_skip_blocks=int(n),
                                 checkpointing_save_flash=precision == "sac")
            conf = root / "trial.toml"
            conf.write_text(toml.dumps(cfg), encoding="utf8")
            print("start", spec, time.ctime(), flush=True)
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", str(conf), str(dst / (spec+".csv")),
                   "--steps", str(options.steps)]
            if options.full:
                cmd.append("--full")
            with (dst / (spec+".log")).open("xb") as log:
                child = env.copy()
                if precision == "gc":
                    child["PYTORCH_ALLOC_CONF"] = "garbage_collection_threshold:0.75"
                if options.check_comfy:
                    os.environ["MOSS_BENCH_CHECK_COMFY"] = "1"
                    check_comfy()
                rc = subprocess.call(cmd, cwd=PROJECT, env=child, stdout=log, stderr=subprocess.STDOUT)
            print("end", spec, rc, time.ctime(), flush=True)
            if rc not in (0, 12):
                raise SystemExit(rc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", nargs=2, type=Path)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--full", action="store_true")
    p.add_argument("--check-comfy", action="store_true", help="Stop if local ComfyUI has queued or active work")
    p.add_argument("--name", default=time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument("cases", nargs="*", default=["int8-0", "int8-8", "int8-10", "int8-12"])
    opts = p.parse_args()
    if opts.worker:
        worker(*opts.worker, opts.steps, opts.full)
    else:
        run(opts)
