"""Process-local registration for a pinned, single-host FlagScale v1 Runner."""
import json
import os
from pathlib import Path
import re
import shlex
import sys

from . import _resolve


def safe_path(value):
    p = Path(value)
    if (not p.is_absolute() or not re.fullmatch(r"/[a-zA-Z0-9_./-]+", str(p))
            or p.resolve(strict=True) != p):
        raise ValueError("absolute local path required")
    return p


def child_command(rid, worker, child):
    return shlex.join([f"FRT_REQUEST_ID={rid}", "python", str(worker), f"--config-path={child}"])


def register(worker, output):
    """Run in a new launcher process. No edits to platform sources or config files."""
    worker, output = safe_path(worker), safe_path(output)
    if not worker.is_file() or not output.is_dir():
        raise ValueError("missing trusted worker or output directory")
    from omegaconf import OmegaConf
    from flagscale.runner.backend.backend_base import BackendBase
    from flagscale.runner.runner_base import TASK_TO_BACKEND_MAP
    from flagscale.runner.runner_factory import RunnerFactory
    if os.environ.get("FLAGSCALE_USE_V1", "1") != "1":
        raise RuntimeError("requires v1 Runner")
    allowed = TASK_TO_BACKEND_MAP.get("inference")
    if not isinstance(allowed, list) or "flashrt" in allowed:
        raise RuntimeError("review installed backend compatibility first")

    class FlashRTBackend(BackendBase):
        def __init__(self, config):
            super().__init__(config)
            task, runner = config.experiment.task, config.experiment.runner
            if (task.type != "inference" or task.backend != "flashrt"
                    or task.entrypoint != str(worker) or runner.type != "ssh"
                    or runner.get("hostfile") is not None or runner.get("nnodes") != 1
                    or runner.get("nproc_per_node") != 1 or config.action not in ("dryrun", "test")):
                raise ValueError("only local foreground inference is supported")
            spec = OmegaConf.to_container(config.inference.flashrt, resolve=True)
            if set(spec) != {"stage", "request"} or spec["stage"] not in ("preview", "plan", "C"):
                raise ValueError("invalid inference config")
            if (spec["stage"] == "preview") != (config.action == "dryrun"):
                raise ValueError("action mismatch")
            _resolve(spec["request"])
            self.rid = spec["request"]["request_id"]
            self.user_script = str(worker)
            self.user_envs = {"FRT_REQUEST_ID": self.rid}
            self.child = output / "inference.yaml"
            self.user_args = [f"--config-path={self.child}"]
            with self.child.open("x") as f:
                json.dump({"flashrt": spec}, f, sort_keys=True)
            print("REGISTERED_BACKEND", type(self).__name__, self.rid, flush=True)

        def generate_run_script(self, config, host, node_rank, cmd, background=True, **kwargs):
            if (host != "localhost" or node_rank != 0 or cmd != child_command(self.rid, worker, self.child)
                    or (background and config.action != "dryrun")):
                raise ValueError("unexpected platform command")
            script = output / "host_localhost_run.sh"
            with script.open("x") as f:
                f.write("#!/bin/bash\nset -euo pipefail\numask 077\nset -C\n")
                f.write(f"{cmd} > {output}/host.output 2>&1\n")
            return str(script)

        def generate_stop_script(self, *args, **kwargs):
            raise NotImplementedError("no background mode")

    RunnerFactory.register_backend("flashrt", FlashRTBackend)
    allowed.append("flashrt")
    if RunnerFactory.get_backend("flashrt") is not FlashRTBackend:
        raise RuntimeError("registration failed")
    return FlashRTBackend
