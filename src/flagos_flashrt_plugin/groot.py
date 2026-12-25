"""NVIDIA GR00T N1.7 LIBERO. Input is preprocessed, no camera or actuation API."""
import os

from .artifacts import FA2, KERNELS, SM120, checkpoint, require_tensor

MODEL = "nvidia/GR00T-N1.7-LIBERO"
# Do not dispatch the separate split-K INT8 Fused backend on this device.
PRECISION = "fp16-fp8-nvfp4"
PROFILES = ("libero10-nvfp4",)
BINARIES = SM120
MAPPED = (KERNELS, FA2)
REQUIRED = ("fp8_residual_norm_quant", "nvfp4_skinny_quantize_weight",
            "nvfp4_skinny_pack_weight", "nvfp4_skinny_gemm", "nvfp4_gemm_bias_res_bf16out",
            "nvfp4_quant", "nvfp4_sf_bytes", "nvfp4_sf_swizzled_bytes", "nvfp4_sf_linear_to_swizzled")
ENV = {"DIT_PDL": "0", "IMAGE_PATH": "fp16", "BB_FUSED": "1", "BB_NVFP4": "",
       "CK_NVFP4": "1", "DIT_FP4_MSE": "4"}
REVISION = "658540327860f93dd2cb9c1ed3e3b10fb792a0eb"
FILES = {
    "LICENSE": [
        10350,
        "5e434ef2817a53e71d0c65c409ee3db0c4d1333f4e49589ec4fd4cf9dd9f44b4"
    ],
    "NOTICE": [
        91,
        "47d193b9e84f19302c148f8967bd054aa590e5e961141b0f3574d4f9f850e967"
    ],
    "libero_10/config.json": [
        2266,
        "ce763f74ad1cda2ca9e67491229cbc5810d83cae675cb4dad839a69a9731fd97"
    ],
    "libero_10/embodiment_id.json": [
        2145,
        "abc4a749389837416a102d9455a8c089336f2e417afb18565703b9944974bc35"
    ],
    "libero_10/model-00001-of-00002.safetensors": [
        4990519232,
        "39b7beaadd9a06c87502f2b741a36f939b84941f37fef757c6177e54e34a5eff"
    ],
    "libero_10/model-00002-of-00002.safetensors": [
        1919980184,
        "8c4fa56f1b4f25a1a842c811e8a12d2bf6d77d73942f9a04f5b876a11bd6d703"
    ],
    "libero_10/processor_config.json": [
        26935,
        "545bb44c7d8caaf5ac82df55b90831271a1469a4e48adcc9a5f469f064f4e121"
    ]
}
LAYOUT = {"grid_thw": ((2, 3), "int64"), "visual_pos_masks": ((1, 149), "bool"),
          "rope_cos": ((1, 149, 128), "float32"), "rope_sin": ((1, 149, 128), "float32")}
FRAME = {"pixel_values": ((512, 1536), "float32"), "input_ids": ((1, 149), "int64")}


def verify_checkpoint(layout):
    return checkpoint(layout, FILES)


def validate_frame(aux):
    if set(aux) != LAYOUT.keys() | FRAME.keys():
        raise ValueError("invalid frame fields")
    for name, (shape, kind) in {**LAYOUT, **FRAME}.items():
        require_tensor(aux[name], shape, kind)


def validate_runtime(kernels, fa2):
    # BB_FUSED is the FP8 producer used by the official pixel-input path.
    # The separate GR00T INT8 split-K library must be absent from this build.
    if hasattr(kernels, "groot_n17_fused_kernels") or hasattr(kernels, "groot_n17_fused_kernel_handle"):
        raise RuntimeError("rebuild with FLASHRT_ENABLE_GROOT_N17_FUSED=OFF")
    if not hasattr(fa2, "fwd_bf16_causal") or any(not hasattr(kernels, k) for k in REQUIRED):
        raise RuntimeError("missing NVFP4, FP8 or FA2 entry point")


def check_policy():
    for key, expected in ENV.items():
        if os.environ.get("FLASHRT_GROOT_N17_" + key) != expected:
            raise ValueError("NVFP4 runtime setting: " + key)


class Engine:
    def __init__(self, layout, profile):
        if profile not in PROFILES:
            raise ValueError("unsupported GR00T profile")
        check_policy()
        from flash_rt import flash_rt_kernels, flash_rt_fa2
        validate_runtime(flash_rt_kernels, flash_rt_fa2)
        from flash_rt.frontends.torch.groot_n17_rtx_fp4 import GrootN17TorchFrontendRtxFP4
        self.profile = profile
        self.model = GrootN17TorchFrontendRtxFP4(
            str(layout.weights / "libero_10"), image_embeds_from_pixels=True,
            num_views=2, embodiment_tag="libero_sim", device="cuda:0")
        if self.model._embodiment_id != 2 or self.model._BB_NVFP4_STAGES:
            raise ValueError("unexpected embodiment or backbone")

    def prepare(self, *, aux):
        validate_frame(aux)
        # The fixed graph accepts only this visual mask, grid and rotary layout.
        self.layout = {k: (aux[k], aux[k]._version) for k in LAYOUT}
        check_policy()
        self.model.set_prompt(aux=aux)

    def predict(self, *, aux, state, noise):
        validate_frame(aux)
        for name, (value, version) in self.layout.items():
            if aux[name] is not value or value._version != version:
                raise ValueError("graph layout changed: " + name)
        require_tensor(state, (1, 1, 132), "float32")
        require_tensor(noise, (1, 40, 132), "bfloat16")
        y = self.model.infer(state, aux=aux, initial_noise=noise, num_inference_timesteps=4)
        require_tensor(y, (1, 40, 132), "float32")
        return y

    def evidence(self):
        check_policy()
        m = self.model
        if not (m._own_image_embeds and m._image_path_fp16 and m._DIT_QUANT == "nvfp4_skinny"
                and m._dit_nvfp4_sites and m._DIT_WEIGHT_MSE_STEPS == 4
                and m._ck_nvfp4["kv_ld"] == 24576 and set(m._ck_nvfp4["groups"]) == {"text", "image"}
                and m._kbb_ids is not None and m._kbb_graph is not None and m._k_dit_graph is not None):
            raise RuntimeError("incomplete pixel-input NVFP4 graph")
        return dict(engine=type(m).__name__, profile=self.profile, precision=PRECISION,
                    num_views=m._num_vit_views, num_steps=m._k_nsteps, embodiment_id=m._embodiment_id,
                    graph=True, tokens=m.Se, image_path="fp16", dit=m._DIT_QUANT, dit_pdl=False,
                    cross_kv="nvfp4", fused_extension=False)
