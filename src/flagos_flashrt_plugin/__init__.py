"""Explicit, process-local FlashRT inference sessions for FlagScale."""
from dataclasses import dataclass
import re

from .integrity import Layout, activate, build, check_loaded
from . import pi05, groot, qwen3

__version__ = "0.1.0.dev4"
_ADAPTERS = {m.MODEL: m for m in (pi05, groot, qwen3)}


def precision_for(model, profile):
    adapter = _ADAPTERS.get(model)
    if adapter is None or profile not in adapter.PROFILES:
        raise ValueError("unsupported model or input convention")
    return getattr(adapter, "PROFILE_PRECISION", {}).get(profile, adapter.PRECISION)


def available_models():
    """Static capabilities. Registration is not proof of a measured result."""
    return {m.MODEL: {"precision": m.PRECISION, "profiles": m.PROFILES,
                      "profile_precision": {p: precision_for(m.MODEL, p) for p in m.PROFILES}}
            for m in _ADAPTERS.values()}


def _resolve(request):
    if (not isinstance(request, dict) or set(request) != {"request_id", "model", "precision", "profile"}
            or not all(isinstance(value, str) for value in request.values())):
        raise ValueError("expected four strings: request_id, model, precision, profile")
    rid = request["request_id"]
    if not isinstance(rid, str) or not re.fullmatch(r"[a-z][a-z0-9-]{2,63}", rid):
        raise ValueError("request_id")
    if request["precision"] != precision_for(request["model"], request["profile"]):
        raise ValueError("unregistered model or precision")
    return _ADAPTERS[request["model"]]


def plan(request, *, layout=Layout()):
    """Prove source and data identity before importing a GPU runtime."""
    adapter = _resolve(request)
    revision, bins = build(layout, adapter.BINARIES)
    model = adapter.verify_checkpoint(layout)
    return {**request, "impl": "flashrt", "revision": revision, "binaries": bins,
            "checkpoint": model, "adapter": adapter.__name__, "version": __version__}


@dataclass
class Session:
    plan: dict
    engine: object
    layout: Layout
    ready: bool = False

    def prepare(self, **inputs):
        if self.ready:
            raise RuntimeError("already prepared")
        self.engine.prepare(**inputs)
        self.ready = True

    def predict(self, **inputs):
        if not self.ready:
            raise RuntimeError("call session.prepare first")
        return self.engine.predict(**inputs)

    def evidence(self):
        if not self.ready:
            raise RuntimeError("session has not started")
        adapter = _resolve({k: self.plan[k] for k in ("request_id", "model", "precision", "profile")})
        return {**self.engine.evidence(), "mapped_extensions": check_loaded(
            self.layout, self.plan["binaries"], adapter.MAPPED)}


def open_session(request, *, layout=Layout(), expected=None):
    """One initialized model per worker. Reuse this session across frames."""
    report = plan(request, layout=layout)
    if expected is not None and report != expected:
        raise ValueError("runtime assets changed after planning")
    adapter = _resolve(request)
    import torch
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (12, 0):
        raise RuntimeError("this build targets one SM120 device")
    activate(layout)
    return Session(report, adapter.Engine(layout, report["profile"]), layout)


def infer(session, **inputs):
    """Steady policy API. No file I/O or model loading in this call."""
    return session.predict(**inputs)
