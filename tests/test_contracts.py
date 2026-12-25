"""Offline contract tests. Python standard library only. No third-party imports."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]
import flagos_flashrt_plugin as plugin
from flagos_flashrt_plugin import flagscale_backend as backend
from preview import config
from quickstart import EXAMPLES, one_call, request


class Requests(unittest.TestCase):
    def test_examples_cover_all_adapters(self):
        models = plugin.available_models()
        self.assertEqual(len(models), 3)
        self.assertEqual(set(models), {entry[0] for entry in EXAMPLES.values()})
        for case in EXAMPLES:
            req = request(case, "demo-id")
            self.assertEqual(plugin._resolve(req).MODEL, req["model"])
            for name in models[req["model"]]["profiles"]:
                with self.subTest(case=case, profile=name):
                    plugin._resolve(dict(req, profile=name, precision=plugin.precision_for(req["model"], name)))
            self.assertEqual(config(case, ROOT, ROOT/"worker.py")["inference"]["flashrt"]["request"],
                             request(case, "preview-" + case))

    def test_precision_tier_and_control_only(self):
        req = request("pi05-skinny", "demo-id")
        self.assertEqual(req["precision"], "nvfp4")
        with patch.dict(os.environ, {"FLASHRT_PI05_SKINNY_PDL": "0"}):
            self.assertEqual(plugin.pi05.frontend_options(req["profile"]), {"precision": "nvfp4"})
            self.assertEqual(plugin.pi05.frontend_options("flagscale-hf457"),
                             {"precision": "bf16", "kernel_mode": "cublaslt"})
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
            plugin.pi05.frontend_options(req["profile"])
        for invalid in (dict(req, precision="bf16"), dict(req, profile="flagscale-hf457"),
                        dict(req, profile="fused-nvfp4")):
            with self.assertRaises(ValueError):
                plugin._resolve(invalid)
        for name in ("groot_n17_fused_kernels", "pi05_fused_nvfp4_kernel_handle"):
            with self.assertRaises(RuntimeError):
                plugin.integrity.reject_fused(NS(**{name: object()}))

    def test_skinny_rejects_incomplete_paths(self):
        with self.assertRaises(RuntimeError):
            plugin.pi05.check_skinny(NS(pipeline=NS(_skinny=True)))

    def test_no_assets_for_invalid_requests(self):
        ok = request("qwen3", "q-123")
        bad = [dict(ok, **kw) for kw in (
            {"model":"unknown"}, {"precision":"auto"}, {"profile":"upstream"}, {"extra":True},
            {"request_id":"x/../../run"}, {"request_id":"x\nbad"}, {"request_id":42},
            {"request_id":"x"*65}, {"request_id":"ab"})]
        with patch.object(plugin, "build") as build:
            for item in bad + [None, [], {}]:
                with self.assertRaises(ValueError):
                    plugin.plan(item)
            build.assert_not_called()

    def test_asset_change_prevents_runtime_import(self):
        req = request("groot", "check-a")
        with (patch.object(plugin, "build", return_value=("rev", {"lib":"old"})) as build,
              patch.object(plugin.groot, "verify_checkpoint", return_value="weight-v1"),
              patch.object(plugin, "activate") as activate):
            plan = plugin.plan(req)
            build.return_value = "rev", {"lib":"new"}
            with self.assertRaisesRegex(ValueError, "changed"):
                plugin.open_session(req, expected=plan)
            activate.assert_not_called()

    def test_public_example_rejects_another_model_plan(self):
        with patch.object(plugin, "open_session") as launch:
            with self.assertRaises(ValueError):
                one_call("qwen3", {}, request("pi05", "request-123"))
            launch.assert_not_called()

    def test_session_is_stateful(self):
        engine = Mock()
        engine.predict.return_value = "answer"
        engine.evidence.return_value = {"ready":True}
        req = dict(request("qwen3", "unit-test"), binaries={})
        session = plugin.Session(req, engine, plugin.Layout())
        with self.assertRaises(RuntimeError):
            plugin.infer(session, ids=[7])
        with self.assertRaises(RuntimeError):
            session.evidence()
        session.prepare(ids=[7])
        with self.assertRaises(RuntimeError):
            session.prepare(ids=[8])
        self.assertEqual(plugin.infer(session, ids=[8]), "answer")
        engine.prepare.assert_called_once_with(ids=[7])
        engine.predict.assert_called_once_with(ids=[8])
        with patch.object(plugin, "check_loaded", return_value=["example.so"]) as check:
            self.assertEqual(session.evidence()["mapped_extensions"], ["example.so"])
            check.assert_called_once_with(session.layout, {}, plugin.qwen3.MAPPED)

    def test_model_guards(self):
        for ids in ([], [True], [-1], [151936], [1]*129):
            with self.assertRaises(ValueError):
                plugin.qwen3.validate_ids(ids)
        plugin.qwen3.validate_ids([0, 151935])
        good = NS(**dict.fromkeys(plugin.groot.REQUIRED, True))
        fa = NS(fwd_bf16_causal=True)
        plugin.groot.validate_runtime(good, fa)
        good.groot_n17_fused_kernels = True
        with self.assertRaisesRegex(RuntimeError, "FUSED=OFF"):
            plugin.groot.validate_runtime(good, fa)
        with patch.dict(os.environ, {"FLASHRT_GROOT_N17_"+k:v for k,v in plugin.groot.ENV.items()}):
            plugin.groot.check_policy()
            os.environ["FLASHRT_GROOT_N17_DIT_PDL"] = "1"
            with self.assertRaises(ValueError):
                plugin.groot.check_policy()


class RunnerConfig(dict):
    __getattr__ = dict.__getitem__


class Registration(unittest.TestCase):
    """Only stand in for FlagScale's API and Posix paths. Never run the generated script."""

    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.worker = self.root / "worker.py"
        self.worker.write_text("# placeholder", encoding="utf8")
        self.allowed = ["example"]
        self.registry = {}
        factory = NS(register_backend=self.registry.__setitem__, get_backend=self.registry.get)
        fake = {
            "omegaconf": NS(OmegaConf=NS(to_container=lambda obj, resolve: obj)),
            "flagscale.runner.backend.backend_base": NS(BackendBase=NSBase),
            "flagscale.runner.runner_base": NS(TASK_TO_BACKEND_MAP={"inference":self.allowed}),
            "flagscale.runner.runner_factory": NS(RunnerFactory=factory),
        }
        for ctx in (patch.dict(sys.modules, fake),
                    patch.dict(os.environ, {"FLAGSCALE_USE_V1":"1"}),
                    patch.object(backend, "safe_path", side_effect=Path),
                    contextlib.redirect_stdout(io.StringIO())):
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)

    def setup_case(self, stage="preview", action="dryrun"):
        job = config("pi05", self.root, self.worker)
        task = NS(**job["experiment"]["task"])
        runner = RunnerConfig(job["experiment"]["runner"])
        spec = dict(job["inference"]["flashrt"], stage=stage)
        return NS(experiment=NS(task=task, runner=runner), action=action, inference=NS(flashrt=spec))

    def test_preview_is_bound_to_one_child(self):
        cls = backend.register(self.worker, self.root)
        self.assertIs(self.registry["flashrt"], cls)
        self.assertEqual(self.allowed, ["example","flashrt"])
        cfg = self.setup_case()
        obj = cls(cfg)
        self.assertEqual(json.loads(obj.child.read_bytes()), {"flashrt":cfg.inference.flashrt})
        cmd = backend.child_command(obj.rid, self.worker, obj.child)
        for host, rank, text in (("other",0,cmd), ("localhost",1,cmd), ("localhost",0,cmd+" --more")):
            with self.assertRaises(ValueError):
                obj.generate_run_script(cfg, host, rank, text)
        script = Path(obj.generate_run_script(cfg, "localhost", 0, cmd))
        self.assertIn(cmd, script.read_text())
        with self.assertRaises(FileExistsError):
            cls(cfg)

    def test_no_other_host_or_stage(self):
        cls = backend.register(self.worker, self.root)
        for stage, action in (("C","dryrun"), ("plan","dryrun"), ("preview","test"), ("other","test")):
            with self.assertRaises(ValueError):
                cls(self.setup_case(stage, action))
        for key, value in (("nnodes",2), ("nproc_per_node",2), ("hostfile","hosts")):
            cfg = self.setup_case()
            cfg.experiment.runner[key] = value
            with self.assertRaises(ValueError):
                cls(cfg)
        self.assertFalse((self.root / "inference.yaml").exists())

    def test_real_stages_cannot_background(self):
        cfg = self.setup_case("plan", "test")
        obj = backend.register(self.worker, self.root)(cfg)
        cmd = backend.child_command(obj.rid, self.worker, obj.child)
        with self.assertRaises(ValueError):
            obj.generate_run_script(cfg, "localhost", 0, cmd, background=True)
        self.assertTrue(Path(obj.generate_run_script(cfg, "localhost", 0, cmd, background=False)).is_file())

    def test_runner_version_and_registration_conflicts(self):
        with patch.dict(os.environ, {"FLAGSCALE_USE_V1":"0"}), self.assertRaises(RuntimeError):
            backend.register(self.worker, self.root)
        self.assertEqual(self.registry, {})
        self.allowed.append("flashrt")
        with self.assertRaises(RuntimeError):
            backend.register(self.worker, self.root)
        self.assertEqual(self.registry, {})


class NSBase:
    def __init__(self, config):
        self.config = config


if __name__ == "__main__":
    unittest.main()
