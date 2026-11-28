"""The launch preset and run config carry the opt-in NPU graph and clear it on a GPU launch."""
import argparse
import tempfile
import unittest
from pathlib import Path

from strata_cli.launch import cmd
from strata_cli.launch.runner import derive_config
from strata_cli.launch.settings import LaunchSettings, flags_text


def settings(*flags):
    parser = argparse.ArgumentParser()
    cmd.add_parsers(parser.add_subparsers(dest="command"))
    return cmd.settings_from_args(parser.parse_args(["launch", *flags]))[0]


class NpuLaunch(unittest.TestCase):
    def test_launch_and_gpu_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "manifest.json").write_text("{}")
            s = settings("--draft-device", "npu", "--draft-offload", "backbone", "--draft-npu-model", directory)
            self.assertEqual((s.drafting, s.parallel), ("dflash2", 1))
            s = LaunchSettings.from_dict(s.to_dict())
            self.assertIn("--draft-device npu", flags_text(s))
            base = {"args": [], "backend": "cuda"}
            cfg = derive_config(base, s, bool_flags=frozenset())
            for flag, expected in [("--draft-device", "npu"), ("--draft-offload", "backbone"),
                                   ("--draft-npu-model", str(Path(directory).resolve()))]:
                self.assertEqual(cfg["args"][cfg["args"].index(flag)+1], expected)
            gpu = derive_config(cfg, settings("--draft-device", "gpu"), bool_flags=frozenset(), prev=cfg)
            self.assertNotIn("--draft-npu-model", gpu["args"])
            self.assertNotIn("--draft-device", gpu["args"])

    def test_conflicting_options(self):
        for flags in [("--draft-npu-model", "."), ("--draft-device", "npu"),
                      ("--draft-device", "npu", "--draft-npu-model", ".", "--parallel", "2")]:
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                settings(*flags)

