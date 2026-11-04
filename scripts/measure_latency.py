#!/usr/bin/env python
"""Measure synthetic Rolling-WAM initialization and steady replan latency.

The timer surrounds the existing rolling_act method, including observation VAE
encoding, joint denoising, and action transfer to CPU. Image preprocessing, text
encoding, action denormalization, video decoding, and simulation are excluded.
Each sample is a reset followed by one initialization and one steady replan.
The same protocol is used for warmup and measurement; reset is outside timing.

By default, construct the configured architecture with random weights, without
downloads or datasets. --checkpoint loads trained MoT/proprio weights and a local
pretrained VAE. This measures model latency, not task success or end-to-end robot
latency. No existing model or evaluation code is patched or instrumented.
--compile-action-infer enables the native reduce-overhead/fullgraph path with
CUDA graphs; observation VAE encoding remains eager.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "libero": "libero_rolling_2cam224_1e-4",
    "robotwin": "robotwin_rolling_3cam_384_1e-4",
}
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO_ROOT / "src"))


@dataclass(frozen=True)
class RunSpec:
    task: str
    image_height: int
    image_width: int
    context_len: int
    text_dim: int
    action_dim: int
    proprio_dim: int | None
    window_blocks: int
    chunk_latents: int
    actions_per_chunk: int
    num_inference_steps: int
    steady_denoising_steps: int
    model_seed: int
    synthetic_seed: int
    compile_action_infer: bool = False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  bash scripts/measure_latency.sh --task libero --gpu-id 0
  bash scripts/measure_latency.sh --gpu-id 0
  bash scripts/measure_latency.sh --checkpoint /path/to/model.pt

Defaults: RoboTwin, random weights, BF16, batch 1, eager execution, CFG=1,
5 warmup pairs and 10 measured initialization/steady pairs. Geometry and
denoising steps come from the task config; checkpoint rolling settings take
precedence when supplied. --num-inference-steps must be divisible by the window.

Checkpoint mode also requires the pretrained Wan VAE in the existing
DIFFSYNTH_MODEL_BASE_PATH cache (default: <repo>/checkpoints), or --vae-path.
No text encoder, simulator, dataset, or dataset_stats.json is needed.
No files are downloaded. Relative CLI paths are relative to your current folder.
Results are printed to the terminal; no result files are created.
""",
    )
    parser.add_argument("--task", default="robotwin", help="libero, robotwin, or a task config name (default: robotwin)")
    parser.add_argument("--gpu-id", type=int, default=0, help="Index within CUDA_VISIBLE_DEVICES")
    parser.add_argument("--checkpoint", type=Path, help="Optional trained Rolling-WAM weights")
    parser.add_argument("--vae-path", type=Path, help="Local Wan2.2 VAE weights, with --checkpoint")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10, help="Number of measured initialization/steady pairs")
    parser.add_argument("--num-inference-steps", type=int, default=None)
    parser.add_argument("--synthetic-seed", type=int, default=0)
    parser.add_argument(
        "--compile-action-infer", action="store_true",
        help="Use native reduce-overhead/fullgraph compilation with CUDA graphs; VAE stays eager.",
    )
    args = parser.parse_args(argv)
    if args.gpu_id < 0 or args.warmup < 0 or args.iters <= 0:
        parser.error("--gpu-id and --warmup must be >= 0; --iters must be > 0")
    if args.compile_action_infer and args.warmup == 0:
        parser.error("--compile-action-infer requires warmup before measurement")
    if args.num_inference_steps is not None and args.num_inference_steps <= 0:
        parser.error("--num-inference-steps must be > 0")
    if not 0 <= args.synthetic_seed < 2**63:
        parser.error("--synthetic-seed must be in [0, 2**63)")
    if args.vae_path is not None and args.checkpoint is None:
        parser.error("--vae-path requires --checkpoint")
    for name in ("checkpoint", "vae_path"):
        value = getattr(args, name)
        if value is not None:
            value = value.expanduser().resolve()
            setattr(args, name, value)
            if not value.is_file():
                parser.error(f"File not found: {value}")
    args.task = TASKS.get(args.task, args.task)
    return args


def load_config(task: str) -> Any:
    from hydra import compose, initialize_config_dir
    from rollingwam.utils.config_resolvers import register_default_resolvers

    register_default_resolvers()
    with initialize_config_dir(config_dir=str(REPO_ROOT / "configs"), version_base=None):
        return compose(config_name="train", overrides=[f"task={task}"])


def resolve_vae_path(cfg: Any, args: argparse.Namespace) -> Path | None:
    if args.checkpoint is None:
        return None
    if args.vae_path is not None:
        return args.vae_path
    base = Path(os.environ.get("DIFFSYNTH_MODEL_BASE_PATH", str(REPO_ROOT / "checkpoints")))
    if cfg.model.redirect_common_files:
        path = base / "DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors"
    else:
        path = base / str(cfg.model.model_id) / "Wan2.2_VAE.pth"
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Pretrained VAE not found: {path}. Please set --vae-path or "
            "DIFFSYNTH_MODEL_BASE_PATH to your existing weights. Nothing was downloaded."
        )
    return path


def restore_checkpoint(model: Any, checkpoint: Path) -> None:
    """Apply the serving loader's strict checks without importing server/dataset code."""
    import torch

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint payload must be a mapping")
    required = {"mot", "rolling", "scheduler"}
    if model.proprio_encoder is not None:
        required.add("proprio_encoder")
    missing = required - payload.keys()
    if missing:
        raise ValueError(f"Checkpoint is missing components: {sorted(missing)}")
    rolling = {
        **model.ROLLING_LEGACY_DEFAULTS,
        **model.normalize_rolling_config(payload["rolling"]),
    }
    if set(rolling) != set(model.ROLLING_KEYS):
        raise ValueError("Checkpoint rolling configuration is incomplete")
    expected_scheduler = {
        "shift": model.train_video_scheduler.shift,
        "num_train_timesteps": model.train_video_scheduler.num_train_timesteps,
    }
    saved_scheduler = payload["scheduler"]
    if not isinstance(saved_scheduler, dict) or any(
        saved_scheduler.get(key) != value for key, value in expected_scheduler.items()
    ):
        raise ValueError(f"Checkpoint scheduler {saved_scheduler!r} does not match {expected_scheduler!r}")
    model.mot.load_state_dict(payload["mot"], strict=True)
    if model.proprio_encoder is not None:
        model.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
    elif "proprio_encoder" in payload:
        raise ValueError("Checkpoint has a proprio encoder but the task config does not")
    model.configure_rolling(**rolling)


def build_model(cfg: Any, device: Any, checkpoint: Path | None, vae_path: Path | None) -> Any:
    import torch
    from omegaconf import OmegaConf
    from rollingwam.models.wan22.action_dit import ActionDiT
    from rollingwam.models.wan22.mot import MoT
    from rollingwam.models.wan22.rollingwam import RollingWAM
    from rollingwam.models.wan22.wan_video_dit import WanVideoDiT
    from rollingwam.models.wan22.wan_video_vae import WanVideoVAE38
    from rollingwam.utils.pytorch_utils import set_global_seed

    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    if model_cfg.pop("_target_") != "rollingwam.runtime.create_rollingwam":
        raise ValueError("The task must configure RollingWAM")
    video_cfg = model_cfg["video_dit_config"]
    action_cfg = model_cfg["action_dit_config"]
    if video_cfg.get("action_conditioned", False) or video_cfg.get("video_attention_mask_mode") != "bidirectional":
        raise ValueError("RollingWAM requires an unconditioned video expert with bidirectional attention")
    video_cfg["use_gradient_checkpointing"] = False
    action_cfg["use_gradient_checkpointing"] = False
    rolling_cfg = RollingWAM.normalize_rolling_config(model_cfg["rolling"])
    set_global_seed(int(cfg.seed))
    old_dtype = torch.get_default_dtype()
    try:
        # Match evaluation's FP32 VAE normalization constants before casting weights.
        torch.set_default_dtype(torch.float32)
        with torch.device(device):
            vae = WanVideoVAE38(z_dim=48, dim=160)
        if vae_path is not None:
            from rollingwam.models.wan22.helpers.io import load_state_dict
            from rollingwam.models.wan22.helpers.state_dict_converters import wan_video_vae_state_dict_converter

            state = load_state_dict(str(vae_path), device="cpu")
            vae.load_state_dict(wan_video_vae_state_dict_converter(state), strict=True)
            del state
        vae = vae.to(device=device, dtype=torch.bfloat16)

        # Avoid a transient full-size FP32 CPU copy of the DiT architectures.
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            video = WanVideoDiT(**video_cfg)
            action = ActionDiT(**action_cfg)
            mot = MoT(mixtures={"video": video, "action": action}, mot_checkpoint_mixed_attn=False)
            scheduler_kwargs = {
                f"{branch}_{key}": value
                for branch in ("video", "action")
                for key, value in model_cfg[f"{branch}_scheduler"].items()
            }
            model = RollingWAM(
                video_expert=video, action_expert=action, mot=mot, vae=vae,
                text_encoder=None, tokenizer=None, text_dim=int(video_cfg["text_dim"]),
                proprio_dim=model_cfg["proprio_dim"], device=str(device),
                torch_dtype=torch.bfloat16, compile_training_denoise=False,
                vae_encode_batch_size=1, compile_vae_encode=False, **scheduler_kwargs,
            )
    finally:
        torch.set_default_dtype(old_dtype)
    model.configure_rolling(**rolling_cfg)
    if checkpoint is not None:
        restore_checkpoint(model, checkpoint)
    # Preserve the normal loader's requires_grad flags; disable autograd per call.
    return model.eval()


def make_run_spec(model: Any, cfg: Any, args: argparse.Namespace) -> RunSpec:
    height, width = map(int, cfg.data.train.video_size)
    steps = int(args.num_inference_steps if args.num_inference_steps is not None else cfg.eval_num_inference_steps)
    window = int(model.window_blocks)
    if steps <= 0 or steps % window:
        raise ValueError(f"num_inference_steps ({steps}) must be positive and divisible by window_blocks ({window})")
    patch_h, patch_w = model.video_expert.patch_size[1:]
    spatial_factor = model.vae.upsampling_factor
    if height <= 0 or width <= 0 or height % (spatial_factor * patch_h) or width % (spatial_factor * patch_w):
        raise ValueError("Input height and width must match the VAE downsampling and DiT patch sizes")
    expected_actions = model.chunk_latents * model.vae.temporal_downsample_factor * int(cfg.data.train.action_video_freq_ratio)
    if model.actions_per_chunk != expected_actions:
        raise ValueError("Checkpoint actions_per_chunk does not match the task's action/video frequency ratio")
    return RunSpec(
        task=args.task, image_height=height, image_width=width,
        context_len=int(cfg.data.train.context_len), text_dim=int(model.text_dim),
        action_dim=int(model.action_expert.action_dim), proprio_dim=model.proprio_dim,
        window_blocks=window, chunk_latents=int(model.chunk_latents),
        actions_per_chunk=int(model.actions_per_chunk), num_inference_steps=steps,
        steady_denoising_steps=steps // window, model_seed=int(cfg.seed),
        synthetic_seed=args.synthetic_seed,
        compile_action_infer=args.compile_action_infer,
    )


def prepare_inputs(spec: RunSpec, device: Any) -> dict[str, Any]:
    import torch

    generator = torch.Generator(device="cpu").manual_seed(spec.synthetic_seed)
    image = torch.rand((1, 3, spec.image_height, spec.image_width), generator=generator)
    image = image.mul_(2.0).sub_(1.0).to(device=device, dtype=torch.bfloat16)
    return {
        "new_frames": image.unsqueeze(2),
        "context": torch.zeros((1, spec.context_len, spec.text_dim), device=device, dtype=torch.bfloat16),
        "context_mask": torch.ones((1, spec.context_len), device=device, dtype=torch.bool),
        "proprio": None if spec.proprio_dim is None else torch.zeros((1, spec.proprio_dim), dtype=torch.float32),
    }


def timed_call(model: Any, spec: RunSpec, inputs: dict[str, Any]) -> tuple[dict[str, Any], float]:
    import torch

    kwargs = dict(inputs, prompt=None, negative_prompt="", text_cfg_scale=1.0,
                  seed=spec.model_seed, num_inference_steps=spec.num_inference_steps,
                  compile_action_infer=spec.compile_action_infer)
    torch.cuda.synchronize(model.device)
    start = time.perf_counter()
    with torch.no_grad():
        output = model.rolling_act(**kwargs)
    torch.cuda.synchronize(model.device)
    return output, (time.perf_counter() - start) * 1000.0


def validate_output(model: Any, output: dict[str, Any], spec: RunSpec) -> None:
    import torch

    expected_shapes = {
        "action": (spec.actions_per_chunk, spec.action_dim),
        "video": (1, model.vae.z_dim, spec.chunk_latents,
                  spec.image_height // model.vae.upsampling_factor,
                  spec.image_width // model.vae.upsampling_factor),
    }
    for name, shape in expected_shapes.items():
        value = output.get(name)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise RuntimeError(f"Invalid {name} output shape: expected {shape}")
        if not torch.isfinite(value).all().item():
            raise RuntimeError(f"Non-finite {name} output; latency result is invalid")
    if output["action"].device.type != "cpu" or output["action"].dtype != torch.float32:
        raise RuntimeError("rolling_act must return CPU float32 actions")
    expected_rungs = list(range((spec.window_blocks - 1) * spec.steady_denoising_steps,
                                0, -spec.steady_denoising_steps))
    if model._rungs != expected_rungs:
        raise RuntimeError("Rolling window did not retain the expected staggered noise levels")


def measure_pairs(model: Any, spec: RunSpec, inputs: dict[str, Any], warmup: int, iters: int) -> list[dict[str, Any]]:
    records = []
    for index in range(warmup + iters):
        model.rolling_reset()
        init_output, init_ms = timed_call(model, spec, inputs)
        steady_output, steady_ms = timed_call(model, spec, inputs)
        validate_output(model, init_output, spec)
        validate_output(model, steady_output, spec)
        del init_output, steady_output
        if index >= warmup:
            records.append({"iteration": index - warmup,
                            "initialization_ms": init_ms, "steady_replan_ms": steady_ms})
    model.rolling_reset()
    return records


def main() -> None:
    args = parse_args()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for latency measurement; please run on a GPU machine")
    if args.gpu_id >= torch.cuda.device_count():
        raise ValueError(f"GPU {args.gpu_id} is not visible; found {torch.cuda.device_count()} CUDA device(s)")
    device = torch.device(f"cuda:{args.gpu_id}")
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("This benchmark requires a GPU with native BF16 support")
    if args.compile_action_infer:
        import torch._dynamo.config as dynamo_config
        import torch._inductor.config as inductor_config

        dynamo_config.suppress_errors = False
        inductor_config.triton.cudagraphs = True
    cfg = load_config(args.task)
    vae_path = resolve_vae_path(cfg, args)
    model = build_model(cfg, device, args.checkpoint, vae_path)
    spec = make_run_spec(model, cfg, args)
    inputs = prepare_inputs(spec, device)
    records = measure_pairs(model, spec, inputs, args.warmup, args.iters)

    mode = "checkpoint" if args.checkpoint is not None else "random_initialization"
    execution = "native torch.compile reduce-overhead/fullgraph, CUDA graphs requested" if args.compile_action_infer else "eager execution"
    lines = [
        "Rolling-WAM latency",
        f"GPU: {torch.cuda.get_device_name(device)} | task: {args.task} | weights: {mode}",
        f"BF16, batch 1, {spec.image_height} × {spec.image_width}, {execution}",
        "Observation VAE: eager",
        f"W={spec.window_blocks}, horizon={spec.window_blocks * spec.actions_per_chunk}, "
        f"actions per call={spec.actions_per_chunk}, init passes={spec.num_inference_steps}, "
        f"steady passes={spec.steady_denoising_steps}",
        f"Warmup pairs: {args.warmup} | measured pairs: {args.iters}",
    ]
    for title, key in (("Initialization", "initialization_ms"), ("Steady replan", "steady_replan_ms")):
        values = [row[key] for row in records]
        lines.append(f"{title}: {statistics.mean(values):.3f} ± {statistics.pstdev(values):.3f} ms (n={args.iters})")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
