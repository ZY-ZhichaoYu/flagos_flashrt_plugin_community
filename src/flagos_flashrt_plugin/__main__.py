"""Small, offline discovery and resource checks. Launch real jobs in FlagScale."""
import argparse
import json

from . import __version__, available_models, plan, precision_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("models", help="list registered contracts without loading the runtime")
    probe = sub.add_parser("plan", help="verify read-only sources, binaries and weights without inference")
    probe.add_argument("model", choices=sorted(available_models()))
    probe.add_argument("--profile", required=True)
    probe.add_argument("--id", required=True, dest="request_id")
    args = parser.parse_args()
    if args.action == "models":
        payload = {"version": __version__, "registered": available_models(), "inference": False}
    else:
        request = dict(model=args.model, profile=args.profile, request_id=args.request_id,
                       precision=precision_for(args.model, args.profile))
        payload = {"local_plan": plan(request), "submitted_to_platform": False, "inference": False}
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
