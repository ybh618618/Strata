"""Unit tests for Qwen4-35B-A3B Windows/Linux CUDA .strata native Vision support and Loop=3 support."""

from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve import qwen4_kind as K  # noqa: E402
from serve import server  # noqa: E402
from strata_cli.launch import adopt, cmd, runner as R, settings as S, store  # noqa: E402
from strata_control import qwen4_family as F, tune_knobs  # noqa: E402


class FeatureACudaStrataVision(unittest.TestCase):
    def test_vision_ready_on_cuda_for_all_strata_builds_with_0175_engine(self):
        self.assertFalse(F.STRATA_BUILD_FLAG_READY["vision"])
        self.assertEqual(F.ENGINE_FEATURE_MIN["vision"], "0.1.75")
        with mock.patch.object(F, "installed_engine_version", return_value="0.1.75.2"):
            self.assertTrue(F.strata_vision_ready())
            for build in F.BUILDS:
                self.assertTrue(F.vision_ready(build, "cuda"), build)
                self.assertTrue(F.vision_ready(build), build)
            args = F.engine_args("C:/m/Qwen4-35B-A3B-Compact.strata", ple="C:/m/ple.gguf", vision="C:/m/Qwen4-35B-A3B-Vision.strata", ctx=32768, backend="cuda")
            self.assertEqual(args[args.index("--vision") + 1], "C:/m/Qwen4-35B-A3B-Vision.strata")

    def test_strata_q4_lite_has_vision_follows_engine_info_images(self):
        svc_yes = object.__new__(server.Service)
        svc_yes.vision = None
        svc_yes.hy4 = svc_yes.inkling = svc_yes.ling32 = False
        svc_yes.q4s = True
        svc_yes.engine = mock.Mock(q4s_engine=True, info={"images": 1})
        self.assertTrue(svc_yes.has_vision())

        svc_no = object.__new__(server.Service)
        svc_no.vision = None
        svc_no.hy4 = svc_no.inkling = svc_no.ling32 = False
        svc_no.q4s = True
        svc_no.engine = mock.Mock(q4s_engine=True, info={"images": 0})
        self.assertFalse(svc_no.has_vision())

    def test_strata_engine_args_passes_native_vision_when_engine_supports_it(self):
        cfg = {
            "exe": "component:strata-q4-lite/strata-q4-lite",
            "arch": F.ARCH,
            "model_name": "qwen4-35b-a3b-compact",
            "backend": "cuda",
            "args": ["--model", "C:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "C:/m/ple.gguf",
                     "--vision", "C:/m/Qwen4-35B-A3B-Vision.strata", "--vision-device", "gpu", "--max-ctx", "32768"],
        }
        with mock.patch.object(F, "required_files_missing", return_value=[]),              mock.patch.object(F, "installed_engine_version", return_value="0.1.75.2"),              mock.patch.object(K, "engine_reads_pictures", return_value=True):
            args = K.strata_engine_args(cfg, announce=False)
        self.assertEqual(args[args.index("--vision") + 1], "C:/m/Qwen4-35B-A3B-Vision.strata")
        self.assertEqual(args[args.index("--vision-device") + 1], "gpu")

        with mock.patch.object(F, "required_files_missing", return_value=[]),              mock.patch.object(F, "installed_engine_version", return_value="0.1.75.2"),              mock.patch.object(K, "engine_reads_pictures", return_value=False):
            args_old = K.strata_engine_args(cfg, announce=False)
        self.assertNotIn("--vision", args_old)
        self.assertNotIn("--vision-device", args_old)

    def test_runner_derive_config_handles_vision_gpu_cpu_off(self):
        with tempfile.TemporaryDirectory() as d:
            vis = Path(d) / F.VISION_FILE
            vis.write_bytes(b"vision")
            model = Path(d) / "Qwen4-35B-A3B-Compact.strata"
            model.write_bytes(b"strata")
            base = {
                "exe": "component:strata-q4-lite/strata-q4-lite",
                "arch": F.ARCH,
                "model_name": "qwen4-35b-a3b-compact",
                "backend": "cuda",
                "port": 8080,
                "drafting": "off",
                "args": ["--model", str(model), "--max-ctx", "32768"],
            }
            with mock.patch.object(F, "installed_engine_version", return_value="0.1.75.2"),                  mock.patch.object(F, "find_vision", return_value=vis):
                cfg_on = R.derive_config(base, S.LaunchSettings(family=F.FAMILY, vision="on"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
                self.assertNotIn("vision", cfg_on)
                self.assertIn("--vision", cfg_on["args"])
                self.assertEqual(cfg_on["args"][cfg_on["args"].index("--vision") + 1], str(vis))

                cfg_cpu = R.derive_config(cfg_on, S.LaunchSettings(family=F.FAMILY, vision="cpu"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
                self.assertNotIn("vision", cfg_cpu)
                self.assertEqual(cfg_cpu["args"][cfg_cpu["args"].index("--vision-device") + 1], "cpu")

                cfg_gpu = R.derive_config(cfg_cpu, S.LaunchSettings(family=F.FAMILY, vision="gpu"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
                self.assertEqual(cfg_gpu["args"][cfg_gpu["args"].index("--vision-device") + 1], "gpu")

                cfg_off = R.derive_config(cfg_gpu, S.LaunchSettings(family=F.FAMILY, vision="off"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
                self.assertNotIn("vision", cfg_off)
                self.assertNotIn("--vision", cfg_off["args"])
                self.assertNotIn("--vision-device", cfg_off["args"])


class FeatureBLoop3Support(unittest.TestCase):
    def test_loop_passes_of_and_engine_args(self):
        self.assertEqual(F.loop_passes_of(None), 0)
        self.assertEqual(F.loop_passes_of("off"), 0)
        self.assertEqual(F.loop_passes_of("on"), 2)
        self.assertEqual(F.loop_passes_of("2"), 2)
        self.assertEqual(F.loop_passes_of(2), 2)
        self.assertEqual(F.loop_passes_of("3"), 3)
        self.assertEqual(F.loop_passes_of(3), 3)

        self.assertEqual(F.loop_engine_args("/m/L.safetensors", "Compact", "cuda", passes=3),
                         ["--loop-adapter", "/m/L.safetensors", "--loop-passes", "3"])
        self.assertEqual(F.loop_engine_args("/m/L.safetensors", "UD-Q4_K_XL", "cuda", passes=3),
                         ["--loop-adapter", "/m/L.safetensors", "--loop-passes", "3", "--loop-coda", "universal"])
        args = F.engine_args("/m/Qwen4-35B-A3B-Compact.strata", loop="/m/L.safetensors", loop_passes=3, ctx=32768)
        self.assertEqual(args[args.index("--loop-passes") + 1], "3")

    def test_cli_flag_accepts_off_on_2_3(self):
        ap = argparse.ArgumentParser()
        sub = ap.add_subparsers()
        cmd.add_parsers(sub)
        for val in ("off", "on", "2", "3"):
            ns = ap.parse_args(["launch", "--family", F.FAMILY, "--loop", val])
            self.assertEqual(ns.loop, val)

    def test_preset_and_derive_config_and_serve_preserve_loop_3(self):
        with tempfile.TemporaryDirectory() as d:
            loop_file = Path(d) / F.LOOP_FILE
            loop_file.write_bytes(b"loop")
            model = Path(d) / "Qwen4-35B-A3B-Compact.strata"
            model.write_bytes(b"model")
            base = {
                "exe": "component:strata-q4-lite/strata-q4-lite",
                "arch": F.ARCH,
                "model_name": "qwen4-35b-a3b-compact",
                "backend": "cuda",
                "port": 8080,
                "drafting": "off",
                "args": ["--model", str(model), "--max-ctx", "32768", "--loop-adapter", str(loop_file), "--loop-passes", "2"],
                F.LOOP_CONFIG_KEY: str(loop_file),
            }
            # 1. Preset round-trip preserves loop="3"
            with mock.patch.dict("os.environ", {"STRATA_LAUNCH_PRESET_DIR": d}):
                saved = store.save(S.LaunchSettings(name="q4-loop3", family=F.FAMILY, model="Compact", loop="3"))
                loaded = store.load("q4-loop3")
                self.assertEqual(saved.loop, "3")
                self.assertEqual(loaded.loop, "3")

            # 2. derive_config sets qwen4_loop_passes=3 and updates --loop-passes to 3
            cfg3 = R.derive_config(base, S.LaunchSettings(family=F.FAMILY, model="Compact", loop="3"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
            self.assertEqual(cfg3[F.LOOP_PASSES_CONFIG_KEY], 3)
            self.assertEqual(cfg3["args"][cfg3["args"].index("--loop-passes") + 1], "3")

            # 3. Re-deriving with loop=None (e.g. serve / launch without overriding --loop) preserves 3 and does NOT reset to 2
            cfg_kept = R.derive_config(cfg3, S.LaunchSettings(family=F.FAMILY, model="Compact", loop=None), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
            self.assertEqual(cfg_kept[F.LOOP_PASSES_CONFIG_KEY], 3)
            self.assertEqual(cfg_kept["args"][cfg_kept["args"].index("--loop-passes") + 1], "3")

            # 4. serve/qwen4_kind.strata_engine_args passes --loop-passes 3
            with mock.patch.object(F, "required_files_missing", return_value=[]):
                serve_args = K.strata_engine_args(cfg_kept, announce=False)
            self.assertEqual(serve_args[serve_args.index("--loop-passes") + 1], "3")

            # 5. Even if args had no --loop-adapter yet, strata_engine_args builds --loop-passes 3 from qwen4_loop_passes
            cfg_key_only = {**cfg_kept, "args": ["--model", str(model), "--max-ctx", "32768"]}
            with mock.patch.object(F, "required_files_missing", return_value=[]):
                serve_args2 = K.strata_engine_args(cfg_key_only, announce=False)
            self.assertEqual(serve_args2[serve_args2.index("--loop-passes") + 1], "3")

    def test_tui_flow_includes_loop_screen_for_qwen4(self):
        try:
            from strata_cli.launch import screens
        except ImportError:
            self.skipTest("textual not installed in this Python")
        ctx = mock.Mock()
        ctx.computer.usable_gpus = [{"index": 0, "vendor": "nvidia"}]
        ctx.settings = S.LaunchSettings(family=F.FAMILY, model="Compact")
        flow = screens.flow_for(ctx, F.FAMILY)
        self.assertIn("loop", flow)
        self.assertEqual([k for k, _ in screens.LoopScreen.CHOICES], ["off", "on", "3"])


if __name__ == "__main__":
    unittest.main()
