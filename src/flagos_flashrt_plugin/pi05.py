"""Adapter for the public v044 two-view policy at the normalized chunk boundary."""
import json
import os
from types import SimpleNamespace

from .integrity import readonly, sha256
from .artifacts import FA2, KERNELS, SM120, require_tensor

MODEL = "lerobot/pi05_libero_finetuned_v044"
PRECISION = "bf16"
SKINNY = "flagscale-hf457-nvfp4-skinny"
PROFILES = ("upstream", "flagscale-hf457", SKINNY)
PROFILE_PRECISION = {SKINNY: "nvfp4"}
PROJECTOR = "model.paligemma_with_expert.paligemma.model.multi_modal_projector.linear."
MAPPED = (FA2, KERNELS)
BINARIES = SM120
WEIGHTS = "877b3ec1130548b69af7f8aeef3ec9d3fc7738040f0b9beb490857ec970997ae"
CONFIG = "2f6d4b96b032593e1de65b391ee7252a70227bff398ef1b94658fea17818142f"
VIEWS = ("observation.images.image", "observation.images.image2")
EMPTY = "observation.images.empty_camera_0"


def verify_checkpoint(layout):
    for name, digest in (("config.json", CONFIG), ("model.safetensors", WEIGHTS)):
        p = layout.weights / name
        readonly(p)
        if sha256(p) != digest:
            raise ValueError(f"incorrect {name}")
    return WEIGHTS


def descriptor(cfg):
    fields = dict(cfg["input_features"])
    if (cfg["type"] != "pi05" or cfg["empty_cameras"] != 1 or EMPTY not in fields
            or tuple(k for k in fields if fields[k]["type"] == "VISUAL") != (*VIEWS, EMPTY)
            or cfg["output_features"]["action"]["shape"] != [7]
            or (cfg["chunk_size"], cfg["num_inference_steps"], cfg["max_action_dim"]) != (50, 10, 32)):
        raise ValueError("incompatible v044 layout")
    # The host binding requires all supplied cameras to be real. Exclude only the
    # declared missing slot. The benchmark keeps a separate padded native baseline.
    fields.pop(EMPTY)
    active = {k: fields[k] for k in VIEWS}
    return SimpleNamespace(config=SimpleNamespace(**{
        **cfg, "empty_cameras": 0, "input_features": fields, "image_features": active}))


def convert(pixels, ids):
    require_tensor(pixels, (2, 3, 224, 224), "float32")
    if (not isinstance(ids, (tuple, list)) or not 0 < len(ids) <= 200
            or any(type(i) is not int or not 0 < i < 257152 for i in ids)):
        raise ValueError("supply only the valid prompt tokens")
    return pixels.mul(2).sub(1).permute(0, 2, 3, 1).contiguous()


def fold_visual_divisor(mapping, width):
    """Fold PaliGemma's y=(xW+b)/sqrt(d) in memory. Do not modify any source tensor."""
    if width != 2048:
        raise ValueError("unknown projector width")
    out = dict(mapping)
    for suffix, expected in (("weight", (width, 1152)), ("bias", (width,))):
        name = PROJECTOR + suffix
        if tuple(out[name].shape) != expected:
            raise ValueError("bad projector shape")
        # The pinned native loader rounds these parameters through BF16.
        out[name] = out[name].bfloat16().float() / (width ** 0.5)
    return out


def frontend_options(profile):
    if profile not in PROFILES:
        raise ValueError("unrecognized projector convention")
    if profile == SKINNY:
        # The LeRobot tier sets kernel_mode and decoder_wide_rows. Repeating them is rejected.
        if os.environ.get("FLASHRT_PI05_SKINNY_PDL") != "0":
            raise ValueError("require FLASHRT_PI05_SKINNY_PDL=0")
        return {"precision": PROFILE_PRECISION[profile]}
    return {"precision": PRECISION, "kernel_mode": "cublaslt"}


def check_skinny(model):
    pipeline = model.pipeline
    expected = {"_skinny": True, "_skinny_wide": True, "_skinny_attn_wide": True,
                "_ffn_fp4": True, "_dec_fp4": True, "fp8_calibrated": True,
                "_mega_requested": False, "_skinny_pdl": False}
    if any(not hasattr(pipeline, k) or bool(getattr(pipeline, k)) != v for k, v in expected.items()):
        raise RuntimeError("unexpected NVFP4 policy path")
    return expected


class Engine:
    def __init__(self, layout, profile):
        from flash_rt.hosts.lerobot.pi05 import build_frontend
        cfg = json.loads((layout.weights / "config.json").read_text())
        options = frontend_options(profile)
        if profile == SKINNY:
            import torch
            if torch.cuda.get_device_properties(0).multi_processor_count != 36:
                raise RuntimeError("skinny trial reviewed only for 36 SMs")
        self.profile = profile
        policy = descriptor(cfg)
        directory = str(layout.weights)
        if profile in ("flagscale-hf457", SKINNY):
            from safetensors.torch import load_file
            raw = load_file(str(layout.weights / "model.safetensors"))
            # Public build_frontend accepts a policy.state_dict() instead of a directory.
            policy.state_dict = lambda: fold_visual_divisor(raw, 2048)
            directory = None
        self.model = build_frontend(
            policy, checkpoint_dir=directory, **options,
            hardware="rtx_sm120", batching="rows", prompt_mode="exact",
            cache_frames=1, vision_pool_factor=1)

    def prepare(self, *, pixels, ids):
        views = convert(pixels, ids)
        self.length = len(ids)
        if self.profile == SKINNY and self.length != 144:
            raise ValueError("skinny trial requires exactly 144 valid tokens")
        self.model.calibrate_samples([dict(prompt_tokens=ids, image_tensors=views)])
        if self.profile == SKINNY:
            check_skinny(self.model)

    def predict(self, *, pixels, ids, noise):
        require_tensor(noise, (1, 50, 32), "float32")
        if len(ids) != self.length:
            raise ValueError("graph prompt length mismatch")
        views = convert(pixels, ids)
        self.model.set_prompt_tokens(ids)
        y = self.model.infer_normalized(dict(image_tensors=views), noise=noise[0])
        if tuple(y.shape) != (50, 32) or str(y.dtype) != "torch.bfloat16":
            raise ValueError("unexpected output")
        return y[..., :7].unsqueeze(0).float().contiguous()

    def evidence(self):
        return dict(profile=self.profile, engine=type(self.model).__name__, pipeline=type(self.model.pipeline).__name__,
                    converted_digest=self.model.weights_digest(), precision=self.model.effective_precision(),
                    graph=bool(self.model.graph_recorded), num_views=2, num_steps=10,
                    prompt_mode="exact", cache_frames=1, fp8_layout=self.model.fp8_layout,
                    path_flags=check_skinny(self.model) if self.profile == SKINNY else {})
