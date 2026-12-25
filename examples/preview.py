"""Generate an illustrative FlagScale V1 preview. No GPU, worker or model execution."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"src"))
sys.path.insert(0, str(HERE))
from quickstart import EXAMPLES, request
from flagos_flashrt_plugin import flagscale_backend as backend
from flagos_flashrt_plugin.integrity import Layout, tree


def config(case, output, worker):
    req = request(case, "preview-" + case)
    return {
        "defaults": ["_self_"], "action":"dryrun",
        "experiment":{"exp_name":req["request_id"], "exp_dir":str(output/"experiment"),
                      "task":{"type":"inference", "backend":"flashrt", "entrypoint":str(worker)},
                      "runner":{"type":"ssh", "hostfile":None, "nnodes":1, "nproc_per_node":1}},
        "inference":{"flashrt":{"request":req, "stage":"preview"},
                     "logging":{"log_dir":str(output), "scripts_dir":str(output)}},
        "hydra":{"run":{"dir":str(output/"hydra")}},
    }


def preview(case, output):
    """Require the pinned platform before allowing its CLI to generate a script."""
    if sys.platform != "linux" or not output.is_absolute() or os.path.lexists(output):
        raise ValueError("Linux and a new absolute work directory required")
    if os.environ.get("FLAGSCALE_USE_V1") != "1":
        raise ValueError("set FLAGSCALE_USE_V1=1 in the isolated CPU environment")
    if Path("/dev/nvidia0").exists() or os.environ.get("CUDA_VISIBLE_DEVICES",""):
        raise RuntimeError("use a CPU-only launch container for this example")
    platform = Layout().platform
    rev = tree(platform, "FlagScale")
    worker = backend.safe_path(HERE/"no_inference.py")
    backend.safe_path(output.parent)
    if not output.name.isascii() or not output.name.replace("-","").replace("_","").isalnum():
        raise ValueError("choose a simple directory name")
    if "flagscale" in sys.modules:
        raise RuntimeError("use a fresh process")
    sys.path.insert(0, str(platform))
    import yaml
    output.mkdir(mode=0o700)
    job = output/"preview.yaml"
    spec = config(case,output,worker)
    with job.open("x",encoding="utf-8") as f:
        yaml.safe_dump(spec, f, sort_keys=False)
    backend.register(worker,output)
    from flagscale import cli
    if Path(cli.__file__).resolve() != platform/"flagscale/cli.py":
        raise RuntimeError("wrong launcher")
    sys.argv = ["flagscale","inference",case,"--config",str(job),"--dryrun"]
    if cli.app(standalone_mode=False) not in (None,0):
        raise RuntimeError("platform preview failed")
    child = output/"inference.yaml"
    spec2 = json.loads(child.read_bytes())
    if spec2 != {"flashrt":spec["inference"]["flashrt"]}:
        raise RuntimeError("different request")
    req = spec2["flashrt"]["request"]
    cmd = backend.child_command(req["request_id"],worker,child)
    script = output/"host_localhost_run.sh"
    if script.read_text().splitlines()[-1] != f"{cmd} > {output}/host.output 2>&1" or (
            output/"host.output").exists():
        raise RuntimeError("unexpected child command or output")
    return dict(state="PREVIEW_ONLY", platform_revision=rev, request=req,
                checked_model_assets=False, inference=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case", choices=EXAMPLES, nargs="?", default="pi05")
    ap.add_argument("--dryrun-in", type=Path, help="only with the pinned, read-only FlagScale V1 tree")
    args = ap.parse_args()
    if not args.dryrun_in:
        out = {"example_only":True,"platform_launched":False,
               "config":config(args.case, PurePosixPath("/work/preview"), PurePosixPath("/examples/no_inference.py"))}
    else:
        out = preview(args.case, args.dryrun_in)
    print(json.dumps(out,sort_keys=True,indent=2))
