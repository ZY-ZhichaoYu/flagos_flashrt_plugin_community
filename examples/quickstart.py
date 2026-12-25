"""Offline start. Print an example request or call the functions from a trusted application."""
import argparse
import json
from pathlib import Path
import sys

# From a source checkout, use this tree only. An installed application imports the package normally.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import flagos_flashrt_plugin as plugin

EXAMPLES = {
    "pi05": ("lerobot/pi05_libero_finetuned_v044", "flagscale-hf457", ("pixels", "ids")),
    "pi05-skinny": ("lerobot/pi05_libero_finetuned_v044", "flagscale-hf457-nvfp4-skinny", ("pixels", "ids")),
    "groot": ("nvidia/GR00T-N1.7-LIBERO", "libero10-nvfp4", ("aux",)),
    "qwen3": ("Qwen/Qwen3-4B", "prefill-last", ("ids",)),
}


def request(case, request_id):
    model, profile, _ = EXAMPLES[case]
    info = plugin.available_models()[model]
    if profile not in info["profiles"]:
        raise ValueError("example no longer matches selected plugin")
    return dict(request_id=request_id, model=model, precision=info["profile_precision"][profile], profile=profile)


def one_call(case, frame, approved_plan, *, layout=plugin.Layout()):
    """In a fresh, preconfigured GPU worker. The caller supplies an earlier verified plugin.plan()."""
    if not isinstance(approved_plan, dict):
        raise ValueError("explicit prior plan required")
    req = request(case, approved_plan["request_id"])
    if any(approved_plan.get(k) != v for k, v in req.items()):
        raise ValueError("request differs from the plan")
    session = plugin.open_session(req, layout=layout, expected=approved_plan)
    import torch
    with torch.no_grad():
        session.prepare(**{k:frame[k] for k in EXAMPLES[case][2]})
        result = plugin.infer(session, **frame)
        return result, session.evidence()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case", choices=EXAMPLES, nargs="?", default="pi05")
    ap.add_argument("--check-assets", action="store_true", help="verify read-only mounts, still no inference")
    args = ap.parse_args()
    req = request(args.case, "example-01")
    data = dict(request=req, inference=False, platform_launched=False, assets_checked=False)
    if args.check_assets:
        data.update(plan=plugin.plan(req), assets_checked=True)
    print(json.dumps(data, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
