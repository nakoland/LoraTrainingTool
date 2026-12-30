"""학습 서버 회귀 시험. my_moss에서 ../venv/Scripts/python.exe -B -m unittest discover -s tests 로 실행."""
import datetime
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import moss_ui as ui


class TrainingFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "output"
        self.out.mkdir()
        self.logs = self.root / "ui_logs"
        self.cp = str(self.root / "train.toml")
        self.ds = self.root / "dataset.toml"
        self.ds.write_text("[[datasets]]\nbatch_size = 4\n", encoding="utf-8")
        self.config()
        self.enterContext(patch.multiple(
            ui, HERE=tmp.name, ROOT=tmp.name, PROFILE_DIR=str(self.root / "profiles"),
            RUN_LOG_DIR=str(self.logs), RUN_NOTES=str(self.root / "notes"), RUN_RATINGS=str(self.root / "ratings"),
            STATE_FILE=str(self.root / "state"), STOP_FILE=str(self.root / "stop"), QUEUE_FILE=str(self.root / "queue"),
            runner=None, studio=Mock(), recycle=Mock(), _run_cache={}, _image_roots=set(),
        ))
        self.enterContext(patch.multiple(ui.moss_notify, QUEUE_MORE_FLAG=str(self.root / "more"),
                                         SHUTDOWN_FLAG=str(self.root / "shutdown"), notify=Mock(),
                                         shutdown_if_requested=Mock(return_value=False)))
        self.enterContext(patch.object(ui.threading.Thread, "start"))
        self.alive = self.enterContext(patch.object(ui, "pid_alive", return_value=True))
        self.enterContext(patch.object(ui, "process_create_time", return_value=12))

    def config(self, name="demo", extra=""):
        Path(self.cp).write_text(f'[output]\noutput_name = "{name}"\noutput_dir = "{self.out.as_posix()}"\n'
                                 f'dataset_config = "{self.ds.as_posix()}"\n{extra}', encoding="utf-8")

    def run_log(self, start, duration, content=""):
        rid = datetime.datetime.fromtimestamp(start).strftime("%Y%m%d_%H%M%S")
        log = self.logs / f"train_{rid}.log"
        ui.snapshot_settings(self.cp, str(self.logs / f"train_{rid}_settings"))
        log.write_text(f'> python moss_train.py --config_file "{self.cp}"\n{content}', encoding="utf-8")
        os.utime(log, (start + duration,) * 2)
        return rid, str(log)

    def state(self, step, batch=1):
        path = self.out / f"demo-step{step:08d}-state"
        path.mkdir()
        (path / "train_state.json").write_text(json.dumps({"current_step": step, "settings": {"batch_size": batch}}))
        return path

    def attach(self, tail):
        self.previous = self.state(1)
        rid, log = self.run_log(1700000000, 90, "steps: 100%|###| 100/100 [01:45<00:00, 1.05s/it]\n" + tail)
        Path(ui.STATE_FILE).write_text(json.dumps(dict(pid=7, ctime=12, log=log, config=self.cp, resume=str(self.previous))))
        ui.runner = ui.TrainRunner()
        self.alive.return_value = False
        return rid, log

    def test_final_save_error_keeps_resume_state(self):
        _, log = self.attach("Traceback (most recent call last)\nOSError: disk full\nmoss_notified error\n")
        ui.runner._tail_once()
        self.assertEqual(ui.runner.progress["pct"], 100)
        self.assertEqual(ui.runner.outcome, "error")
        self.assertEqual(ui._run_status(log, ui._parse_run_log(log)), "error")
        self.assertTrue(self.previous.exists())

    def test_progress_alone_cannot_authorize_cleanup(self):
        _, log = self.attach("")
        ui.runner._tail_once()
        self.assertTrue(self.previous.exists())
        self.assertEqual(ui.runner.outcome, "error")
        ui.runner = None
        self.assertEqual(ui._run_status(log, ui._parse_run_log(log)), "ended")

    def test_success_after_reattach(self):
        _, log = self.attach("moss_notified done\n")
        ui.runner._tail_once()
        self.assertEqual(ui.runner.outcome, "done")
        self.assertFalse(self.previous.exists())
        self.assertEqual(ui._run_status(log, ui._parse_run_log(log)), "done")

    def test_legacy_log(self):
        _, log = self.run_log(1700000000, 30, "2026-10-10 11:12:13 INFO     model saved.   train_network.py:1865\n")
        self.assertEqual(ui._run_status(log, ui._parse_run_log(log)), "done")
        self.assertFalse(ui._log_result("No model saved.\n")[0])

    def test_offline_failure_overrides_old_progress_verdict(self):
        self.attach("moss_notified error\n")
        path = Path(ui.STATE_FILE)
        path.write_text(json.dumps({**json.loads(path.read_text()), "outcome": "done", "exit_code": "?"}))
        self.assertEqual(ui.TrainRunner().outcome, "error")
        self.assertTrue(self.previous.exists())

    def test_finish_only_after_last_chunk(self):
        self.attach("moss_notified done\n" + ("x" * 4095 + "\n") * 1024 + "moss_notified error\n")
        ui.runner._tail_once()
        self.assertIsNone(ui.runner.outcome)
        ui.runner._tail_once()
        self.assertEqual(ui.runner.outcome, "error")
        self.assertTrue(self.previous.exists())

    def test_stop_with_new_checkpoint(self):
        new = self.state(2)
        self.attach(f"moss_stopped {new}\n")
        # 새 상태의 파일 시각이 더 이르더라도 정리 대상에서 명시적으로 제외한다.
        os.utime(new / "train_state.json", (1600000000,) * 2)
        ui.runner._tail_once()
        self.assertEqual(ui.runner.outcome, "stopped")
        self.assertTrue(new.exists())
        self.assertFalse(self.previous.exists())

    def test_numeric_name_does_not_remove_another_models_resume(self):
        other = self.state(1)
        os.utime(other / "train_state.json", (1600000000,) * 2)
        path = self.out / "demo-261212-state"
        path.mkdir()
        (path / "train_state.json").write_text("{}")
        ui.remove_resumed_states(str(path))
        self.assertTrue(other.exists())
        self.assertFalse(path.exists())

    def test_restore_only_current_snapshot_after_reattach(self):
        other, _ = self.run_log(1699999800, 60)
        current, _ = self.attach("")
        self.alive.return_value = True
        self.config("edited")
        with self.assertRaises(RuntimeError):
            ui.run_settings_compare(other, restore=True)
        ui.run_settings_compare(current, restore=True)
        self.assertEqual(ui.output_key(self.cp)[1], "demo")

    def test_deleting_old_run_excludes_next_run(self):
        start = 1700000000
        old, _ = self.run_log(start, 100)
        new, _ = self.run_log(start + 101, 60)
        model = self.out / "demo.safetensors"
        sample = self.out / "sample" / "demo_e000001_00_20231120000000_9.png"
        sample.parent.mkdir()
        state = self.state(2)
        for p in (model, sample, state / "train_state.json"):
            p.touch()
            os.utime(p, (start + 120,) * 2)
        earlier = self.out / "demo-000001.safetensors"
        earlier.touch()
        os.utime(earlier, (start + 99,) * 2)
        ui.run_delete(old, confirm=True)
        targets = ui.recycle.call_args.args[0]
        self.assertIn(earlier.as_posix(), targets)
        for p in (model, sample, state):
            self.assertNotIn(p.as_posix(), targets)
        summary = ui.run_delete(new)
        self.assertEqual([summary[k] for k in ("models", "samples", "states")], [1, 1, 1])

    def test_save_as_uses_unique_output_name(self):
        for _ in range(2):
            result = ui.save_profile(dict(config_path=self.cp, name="clone", config={"output_name": "edited", "seed": 42}))
            cfg = ui.flatten_config(ui.tomllib.loads(ui.read_text(result["config_path"])))
            self.assertEqual(cfg["output_name"], result["name"])
            self.assertEqual(cfg["seed"], 42)
        self.assertTrue(result["name"].endswith(" (2)"))
        self.assertEqual(ui.output_key(self.cp)[1], "demo")

    def test_prompts_cannot_overwrite_toml(self):
        before = [p.read_bytes() for p in (Path(self.cp), self.ds)]
        for dest in (self.cp, str(self.ds)):
            with self.assertRaises(ValueError):
                ui.save_all(dict(config_path=self.cp, config={"sample_prompts": dest}, prompts="new prompt"))
        with self.assertRaises(ValueError):
            ui.save_all(dict(config_path=self.cp, config={"dataset_config": self.cp}))
        self.assertEqual(before, [p.read_bytes() for p in (Path(self.cp), self.ds)])

    def test_dop_uses_effective_batch_size(self):
        self.state(5)
        self.config(extra="dop = true\n")
        self.assertEqual(ui.resume_states(self.cp)[0]["warnings"], [])
        self.config(extra="dop = true\nslider = true\n")
        self.assertTrue(ui.resume_states(self.cp)[0]["warnings"])
        self.config()
        self.assertTrue(ui.resume_states(self.cp)[0]["warnings"])

    def queue(self):
        self.enterContext(patch.object(ui, "analyze", return_value={"issues": []}))
        runner = Mock(log_path=str(self.root / "next.log"), exit_code=None)
        runner.running.return_value = False
        queue = ui.TrainQueue(runner)
        queue.set_items([{"config": self.cp}])
        return queue

    def test_new_conflict_pauses_queue(self):
        q = self.queue()
        self.assertTrue(q.start()["ok"])
        (self.out / "demo.safetensors").touch()
        q._next()
        q.runner.start.assert_not_called()
        self.assertFalse(q.active)
        self.assertEqual(q.pending(), 1)
        signature = q.start()["conflicts"][0]["signature"]
        self.assertTrue(q.start([signature])["ok"])
        q._next()
        q.runner.start.assert_called_once()

    def test_approval_does_not_cover_replacement(self):
        q = self.queue()
        target = self.out / "demo.safetensors"
        target.touch()
        signature = q.start()["conflicts"][0]["signature"]
        target.write_bytes(b"new")
        self.assertIn("conflicts", q.start([signature]))
        self.assertTrue(q.start(True)["ok"])
        target.write_bytes(b"newer")
        q._next()
        q.runner.start.assert_not_called()
        self.assertFalse(q.active)

    def test_approval_does_not_transfer_to_changed_output(self):
        q = self.queue()
        (self.out / "demo.safetensors").touch()
        self.assertTrue(q.start(True)["ok"])
        self.config(name="another")
        (self.out / "another.safetensors").touch()
        q._next()
        q.runner.start.assert_not_called()
        self.assertEqual(q.pending(), 1)

    def test_appended_job_keeps_confirmation(self):
        q = self.queue()
        q.set_items([])
        q.runner.running.return_value = True
        q.runner.config_path = None
        (self.out / "demo.safetensors").touch()
        signature = q.append(self.cp)["conflicts"][0]["signature"]
        self.assertTrue(q.append(self.cp, overwrite=[signature])["ok"])
        q = ui.TrainQueue(q.runner)
        q.runner.running.return_value = False
        q._next()
        q.runner.start.assert_called_once()

    @unittest.skipUnless(os.name == "nt", "Windows 파일 이름 비교")
    def test_windows_case_conflict(self):
        q = self.queue()
        (self.out / "DEMO-000002.safetensors").touch()
        self.assertEqual(ui.existing_outputs(self.cp)["models"], 1)
        other = self.root / "other.toml"
        other.write_text(ui.read_text(self.cp).replace("demo", "DEMO"), encoding="utf-8")
        q.set_items([{"config": self.cp}, {"config": str(other)}])
        self.assertIn("problems", q.start())

    def test_numeric_suffix_keeps_final_model(self):
        import moss_extras

        class Sink:
            def _save_model(self, **kwargs):
                return kwargs["ckpt_name"]

        class Trainer(moss_extras.ExtrasMixin, Sink):
            pass

        name = "demo-261212"
        self.config(name)
        args = SimpleNamespace(output_name=name, max_train_epochs=10, save_every_n_epochs=1, save_max_count=1)
        final = name + ".safetensors"
        trainer = Trainer()
        self.assertEqual(trainer._save_model(args=args, ckpt_name=final), final)
        self.assertIsNone(trainer._save_model(args=args, ckpt_name=name + "-000005.safetensors"))
        (self.out / final).touch()
        self.assertEqual(ui.existing_outputs(self.cp)["models"], 1)
        self.assertEqual(ui.output_groups(str(self.out), name)[0]["name"], name)
