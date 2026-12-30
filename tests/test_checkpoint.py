import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import moss_checkpoint as cp


class CheckpointSettings(unittest.TestCase):
    def test_values(self):
        for value in (0, 8, cp.DIT_BLOCKS, "8"):
            self.assertEqual(cp.skip_count(value), int(value))
        for value in (-1, cp.DIT_BLOCKS + 1, 1.5, True, None, "1.5", ""):
            with self.subTest(value=value), self.assertRaises(ValueError):
                cp.skip_count(value)

    def apply(self, count, gradient=True, offload=False, n_layers=12):
        layers = [Mock() for _ in range(n_layers)]
        args = SimpleNamespace(checkpointing_skip_blocks=count, gradient_checkpointing=gradient,
                               unsloth_offload_checkpointing=offload)
        acc = Mock()
        acc.unwrap_model.return_value.layers = layers
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            cp.apply_skip(args, acc, object())
        return [m.disable_gradient_checkpointing.call_count for m in layers], captured.getvalue()

    def test_prefix(self):
        calls, message = self.apply(8)
        self.assertEqual(calls, [1] * 8 + [0] * 4)
        self.assertIn("8/12", message)
        self.assertEqual(self.apply(0), ([0] * 12, ""))
        self.assertEqual(self.apply(12)[0], [1] * 12)

    def test_no_misleading_log(self):
        for grad, offload in ((True, True), (False, False), (False, True)):
            calls, message = self.apply(8, grad, offload)
            self.assertEqual(calls, [0] * 12)
            self.assertIn("무시", message)
            self.assertNotIn("8/12", message)

    def test_shorter_model(self):
        with self.assertRaises(ValueError):
            self.apply(9, n_layers=8)

    def test_flash_compatibility(self):
        cfg = dict(gradient_checkpointing=True, attn_mode="flash", checkpointing_skip_blocks=8)
        self.assertIsNone(cp.flash_inactive_reason(cfg))
        for changes in (dict(gradient_checkpointing=False), dict(attn_mode="torch"), dict(unsloth_offload_checkpointing=True),
                        dict(cpu_offload_checkpointing=True), dict(checkpointing_skip_blocks=cp.DIT_BLOCKS)):
            self.assertTrue(cp.flash_inactive_reason(cfg | changes))

    def test_ui_checks_pending_toml(self):
        import moss_ui
        path = "test-checkpoint.toml"
        for v, expected in (("true", "error"), ("-1", "error"), ("43", "error"), ("1.5", "error"),
                            ("8", None), ("10", "info"), ("12", "warn"), ("42", "warn")):
            with self.subTest(v=v):
                config = f"[memory]\ngradient_checkpointing=true\ncheckpointing_skip_blocks={v}\n"
                issues = moss_ui.analyze(path, {path: config})["issues"]
                levels = [issue["level"] for issue in issues if issue.get("key") == "checkpointing_skip_blocks"]
                self.assertEqual(levels, [expected] if expected else [])

    def test_ui_round_trip(self):
        import moss_ui
        import tomllib
        lines = ["[memory]", "gradient_checkpointing = true"]
        for key, value in (("checkpointing_skip_blocks", 8), ("checkpointing_save_flash", True)):
            lines = moss_ui.toml_set(lines, None, 0, key, value)
        config = tomllib.loads("\n".join(lines))
        self.assertIs(config["memory"]["checkpointing_save_flash"], True)
        self.assertEqual(config["memory"]["checkpointing_skip_blocks"], 8)
        lines = moss_ui.toml_set(lines, None, 0, "checkpointing_save_flash", None)
        self.assertNotIn("checkpointing_save_flash", tomllib.loads("\n".join(lines))["memory"])
