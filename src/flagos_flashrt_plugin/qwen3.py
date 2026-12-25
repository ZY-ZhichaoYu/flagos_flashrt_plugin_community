"""Dense Qwen3-4B BF16. Compute one last-position logit vector, no decoding loop."""
from .artifacts import KERNELS, FA2, SM120, checkpoint, require_tensor

MODEL = "Qwen/Qwen3-4B"
PRECISION = "bf16"
PROFILES = ("prefill-last",)
BINARIES = SM120
MAPPED = (KERNELS, FA2)
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
FILES = {
    "LICENSE": [
        11343,
        "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"
    ],
    "config.json": [
        726,
        "8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a"
    ],
    "generation_config.json": [
        239,
        "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2"
    ],
    "model-00001-of-00003.safetensors": [
        3957900840,
        "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223"
    ],
    "model-00002-of-00003.safetensors": [
        3987450520,
        "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5"
    ],
    "model-00003-of-00003.safetensors": [
        99630640,
        "e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1"
    ],
    "model.safetensors.index.json": [
        32819,
        "6dc0981b8829fead746441f68f38f24c5ca4a3a66351f652c26c6df0efc43ab2"
    ],
    "tokenizer.json": [
        11422654,
        "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    ],
    "tokenizer_config.json": [
        9732,
        "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101"
    ]
}


def verify_checkpoint(layout):
    return checkpoint(layout, FILES)


def validate_ids(ids):
    if (not isinstance(ids, (tuple, list)) or not 1 <= len(ids) <= 128 or
            any(type(i) is not int or not 0 <= i < 151936 for i in ids)):
        raise ValueError("1..128 integer Qwen3 token IDs required")


class Engine:
    def __init__(self, layout, profile):
        from flash_rt import flash_rt_fa2, flash_rt_kernels
        from flash_rt.models.qwen3.prefill_bf16 import KERNEL_SYMBOLS
        from flash_rt.frontends.torch.qwen3_4b_rtx import Qwen3_4BTorchFrontendRtx
        if (profile not in PROFILES or not hasattr(flash_rt_fa2, "fwd_bf16_causal") or
                not all(hasattr(flash_rt_kernels, k) for k in KERNEL_SYMBOLS)):
            raise ValueError("requires SM120 BF16 prefill kernels")
        self.profile = profile
        self.model = Qwen3_4BTorchFrontendRtx(str(layout.weights), device="cuda:0",
                                             max_seq=128, cuda_graphs=False, rope_inv_freq="fp32",
                                             autotune_gemms=False)

    def prepare(self, *, ids):
        validate_ids(ids)
        self.length = len(ids)

    def predict(self, *, ids):
        validate_ids(ids)
        if len(ids) != self.length:
            raise ValueError("fixed prompt length for the measurement")
        out = self.model.forward_prefill(ids, logits_to_keep=1)
        require_tensor(out, (1, 151936), "bfloat16")
        return out

    def evidence(self):
        return dict(engine=type(self.model).__name__, profile=self.profile, precision=PRECISION,
                    attention=type(self.model._rt.attention).__name__,
                    tokens=self.length, graph=False, rope_inv_freq="fp32", logits_to_keep=1,
                    autotune_gemms=False)
