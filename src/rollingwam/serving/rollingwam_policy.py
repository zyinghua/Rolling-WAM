"""RollingWAM policy adapter for streaming observation-to-action inference."""

from __future__ import annotations

import logging
import math
import tempfile
import threading
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import imageio
import numpy as np
import torch
import torchvision.transforms.functional as transforms_F
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from rollingwam.datasets.dataset_utils import (
    CenterCrop,
    Normalize,
    ResizeSmallestSideAspectPreserving,
)
from rollingwam.datasets.lerobot.text_cache import DEFAULT_PROMPT
from rollingwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from rollingwam.utils.config_resolvers import register_default_resolvers

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_ROOT = PROJECT_ROOT / "configs"

register_default_resolvers()


def _model_dtype(mixed_precision: str) -> torch.dtype:
    precision = str(mixed_precision).strip().lower()
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    raise ValueError(
        f"Unsupported mixed precision {mixed_precision!r}; expected no, fp16, or bf16."
    )


def _find_ancestor_file(checkpoint_path: Path, filename: str) -> Path | None:
    for parent in checkpoint_path.parents:
        candidate = parent / filename
        if candidate.is_file():
            return candidate
    return None


def _resolve_stats_path(checkpoint_path: Path, dataset_stats_path: str | None) -> Path:
    if dataset_stats_path:
        path = Path(dataset_stats_path).expanduser().resolve()
    else:
        path = _find_ancestor_file(checkpoint_path, "dataset_stats.json")
        if path is None:
            raise FileNotFoundError(
                "Could not derive dataset_stats.json from the checkpoint. "
                "Pass --dataset-stats explicitly."
            )
    if not path.is_file():
        raise FileNotFoundError(f"Dataset statistics not found: {path}")
    return path


def _compose_task_config(task_config: str) -> DictConfig:
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_ROOT)):
        return compose(config_name="train", overrides=[f"task={task_config}"])


def _load_training_config(
    checkpoint_path: Path,
    config_path: str | None,
    task_config: str | None,
) -> tuple[DictConfig, Path | None]:
    if config_path:
        resolved = Path(config_path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Training config not found: {resolved}")
        return OmegaConf.load(resolved), resolved

    run_config = _find_ancestor_file(checkpoint_path, "config.yaml")
    if run_config is not None and run_config.is_file():
        return OmegaConf.load(run_config), run_config

    if not task_config:
        raise FileNotFoundError(
            "Could not derive config.yaml from the checkpoint. Pass --config or "
            "--task-config explicitly."
        )

    logger.warning(
        "No config.yaml found above %s; composing current task config %s. "
        "Pass --config to avoid configuration drift.",
        checkpoint_path,
        task_config,
    )
    return _compose_task_config(task_config), None


def _load_inference_checkpoint(model: Any, checkpoint_path: Path) -> int | None:
    """Load every model component required for action inference."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint payload must be a dict, got {type(payload).__name__}.")

    required = {"mot", "proprio_encoder", "rolling", "scheduler"}
    missing = required - set(payload)
    if missing:
        raise ValueError(
            "The checkpoint is missing components required for action inference: "
            f"{sorted(missing)}."
        )
    if model.proprio_encoder is None:
        raise ValueError("The configured model has no proprio encoder.")

    rolling = payload["rolling"]
    if isinstance(rolling, dict):
        # Preserve the original attention behavior for checkpoints predating
        # optional rolling settings, while still requiring all structural keys.
        rolling = {**model.ROLLING_LEGACY_DEFAULTS, **model.normalize_rolling_config(rolling)}
    expected_rolling_keys = set(model.ROLLING_KEYS)
    if not isinstance(rolling, dict) or set(rolling) != expected_rolling_keys:
        got = sorted(rolling) if isinstance(rolling, dict) else type(rolling).__name__
        raise ValueError(
            "Checkpoint rolling configuration is incomplete: "
            f"expected {sorted(expected_rolling_keys)}, got {got}."
        )

    scheduler = payload["scheduler"]
    expected_scheduler = {
        "shift": model.train_video_scheduler.shift,
        "num_train_timesteps": model.train_video_scheduler.num_train_timesteps,
    }
    if not isinstance(scheduler, dict) or any(
        scheduler.get(key) != value for key, value in expected_scheduler.items()
    ):
        raise ValueError(
            f"Checkpoint scheduler {scheduler!r} does not match config {expected_scheduler!r}."
        )

    model.mot.load_state_dict(payload["mot"], strict=True)
    model.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
    model.configure_rolling(**rolling)
    step = payload.get("step")
    del payload
    return None if step is None else int(step)


def _flat_dimension(raw_shape: Any, *, name: str) -> int:
    if isinstance(raw_shape, int):
        dimension = int(raw_shape)
    else:
        try:
            dimension = math.prod(int(value) for value in raw_shape)
        except TypeError as exc:
            raise ValueError(f"{name} raw_shape must be an integer or a sequence.") from exc
    if dimension < 1:
        raise ValueError(f"{name} raw_shape must contain at least one value.")
    return dimension


class RollingWAMPolicy:
    """Serve image/state observations using the preprocessing saved with a checkpoint."""

    def __init__(
        self,
        *,
        model: Any,
        processor: Any,
        video_size: tuple[int, int],
        num_inference_steps: int = 10,
        text_cfg_scale: float = 1.0,
        negative_prompt: str = "",
        seed: int | None = None,
        compile_action_infer: bool = False,
        embodiment: str = "default",
        image_keys: Sequence[str] | None = None,
        state_key: str | None = None,
        action_key: str | None = None,
        concat_multi_camera: str | None = None,
        default_instruction: str = "",
        fps: float,
        save_imagined_rollouts: bool = False,
        imagined_dir: str | Path | None = None,
    ) -> None:
        self.model = model
        self.processor = processor
        self.video_size = tuple(int(v) for v in video_size)
        self.num_inference_steps = int(num_inference_steps)
        self.text_cfg_scale = float(text_cfg_scale)
        self.negative_prompt = str(negative_prompt)
        self.seed = seed
        self.compile_action_infer = bool(compile_action_infer)
        self.embodiment = str(embodiment)
        self.default_instruction = str(default_instruction)
        self.fps = float(fps)
        self._lock = threading.RLock()
        self._active_instruction: str | None = None

        if len(self.video_size) != 2 or min(self.video_size) < 1:
            raise ValueError(f"video_size must be positive [H,W], got {self.video_size}.")
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError(f"fps must be positive and finite, got {self.fps}.")
        if self.num_inference_steps < 1:
            raise ValueError("num_inference_steps must be positive.")
        if self.num_inference_steps % int(self.model.window_blocks) != 0:
            raise ValueError(
                f"num_inference_steps ({self.num_inference_steps}) must be divisible by "
                f"checkpoint window_blocks ({self.model.window_blocks})."
            )
        if int(self.model.actions_per_chunk) < 1:
            raise ValueError("Checkpoint actions_per_chunk must be positive.")
        if self.processor.action_state_transforms is not None:
            raise ValueError(
                "This policy requires action_state_transforms=null; transformed action/state "
                "spaces are not supported for streaming inference."
            )

        image_meta = self.processor.shape_meta["images"]
        state_meta = self.processor.shape_meta["state"]
        action_meta = self.processor.shape_meta["action"]
        if not image_meta:
            raise ValueError("Streaming inference requires at least one image field.")
        if len(state_meta) != 1 or len(action_meta) != 1:
            raise ValueError("Streaming inference requires exactly one state and one action field.")
        if int(self.processor.num_output_cameras) != len(image_meta):
            raise ValueError(
                f"Processor num_output_cameras={self.processor.num_output_cameras} does not match "
                f"the {len(image_meta)} configured image fields."
            )

        self._image_meta = list(image_meta)
        self._state_meta = state_meta[0]
        self._action_meta = action_meta[0]
        self.state_dim = _flat_dimension(self._state_meta["raw_shape"], name="state")
        self.action_dim = _flat_dimension(self._action_meta["raw_shape"], name="action")
        if int(self.model.action_expert.action_dim) != self.action_dim:
            raise ValueError(
                f"Model action dimension {self.model.action_expert.action_dim} does not match "
                f"processor dimension {self.action_dim}."
            )
        if self.model.proprio_dim is None or int(self.model.proprio_dim) != self.state_dim:
            raise ValueError(
                f"Model proprio dimension {self.model.proprio_dim} does not match processor "
                f"dimension {self.state_dim}."
            )
        if isinstance(image_keys, str):
            image_keys = [image_keys]
        if image_keys is None:
            image_keys = [str(meta["key"]) for meta in self._image_meta]
        self.image_keys = tuple(str(key) for key in image_keys)
        if len(self.image_keys) != len(self._image_meta):
            raise ValueError(
                f"Expected {len(self._image_meta)} request image keys, got {len(self.image_keys)}."
            )
        self.state_key = str(state_key or self._state_meta["key"])
        self.action_key = str(action_key or self._action_meta["key"])
        self.concat_multi_camera = (
            None if concat_multi_camera is None else str(concat_multi_camera).strip().lower()
        )
        for name, key in (
            ("state_key", self.state_key),
            ("action_key", self.action_key),
            ("embodiment", self.embodiment),
        ):
            if not key.strip():
                raise ValueError(f"{name} must not be empty.")
        if any(not key.strip() for key in self.image_keys):
            raise ValueError("Request image keys must not be empty.")
        if len(set(self.image_keys)) != len(self.image_keys):
            raise ValueError(f"Request image keys must be unique, got {self.image_keys}.")
        if len(self.image_keys) > 1 and self.concat_multi_camera not in {
            "horizontal",
            "vertical",
            "robotwin",
        }:
            raise ValueError(
                "Multiple image fields require concat_multi_camera to be horizontal, "
                "vertical, or robotwin."
            )
        self._final_resize = ResizeSmallestSideAspectPreserving(
            args={"img_h": self.video_size[0], "img_w": self.video_size[1]}
        )
        self._final_crop = CenterCrop(
            args={"img_h": self.video_size[0], "img_w": self.video_size[1]}
        )
        self._final_normalize = Normalize(args={"mean": 0.5, "std": 0.5})

        self.save_imagined_rollouts = bool(save_imagined_rollouts)
        self.imagined_dir: Path | None = None
        self._imagined_writer: Any = None
        self._imagined_path: Path | None = None
        self._imagined_chunks = 0
        self._imagined_session = -1
        if self.save_imagined_rollouts:
            if imagined_dir is None or not str(imagined_dir).strip():
                raise ValueError("Saving imagined rollouts requires imagined_dir.")
            frames_per_chunk = int(self.model.vae.temporal_downsample_factor) * int(self.model.chunk_latents)
            self._imagined_fps = self.fps * frames_per_chunk / int(self.model.actions_per_chunk)
            if not math.isfinite(self._imagined_fps) or self._imagined_fps <= 0:
                raise ValueError("Checkpoint geometry must give a positive, finite imagined video FPS.")
            output_root = Path(imagined_dir).expanduser().resolve()
            output_root.mkdir(parents=True, exist_ok=True)
            self.imagined_dir = Path(tempfile.mkdtemp(
                prefix=datetime.now().strftime("run_%Y%m%d_%H%M%S_"), dir=output_root,
            ))
            logger.info("Saving imagined rollouts to %s | fps=%g",
                        self.imagined_dir, self._imagined_fps)
        self.reset()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        *,
        dataset_stats_path: str | None = None,
        config_path: str | None = None,
        task_config: str | None = None,
        device: str = "cuda",
        mixed_precision: str = "bf16",
        num_inference_steps: int = 10,
        text_cfg_scale: float = 1.0,
        negative_prompt: str = "",
        seed: int | None = None,
        compile_action_infer: bool = False,
        compile_vae_encode: bool = False,
        vae_encode_batch_size: int = 1,
        embodiment: str = "default",
        image_keys: Sequence[str] | None = None,
        state_key: str | None = None,
        action_key: str | None = None,
        default_instruction: str = "",
        fps: float,
        save_imagined_rollouts: bool = False,
        imagined_dir: str | Path | None = None,
    ) -> "RollingWAMPolicy":
        checkpoint = Path(checkpoint_path).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"RollingWAM checkpoint not found: {checkpoint}")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device {device!r} requested, but CUDA is unavailable.")

        cfg, loaded_config = _load_training_config(checkpoint, config_path, task_config)
        stats_path = _resolve_stats_path(checkpoint, dataset_stats_path)

        model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
        model_cfg.load_text_encoder = True
        model_cfg.skip_dit_load_from_pretrain = True
        model_cfg.action_dit_pretrained_path = None
        model_cfg.compile_vae_encode = bool(compile_vae_encode)
        model_cfg.vae_encode_batch_size = int(vae_encode_batch_size)

        model = instantiate(
            model_cfg,
            model_dtype=_model_dtype(mixed_precision),
            device=device,
        )
        checkpoint_step = _load_inference_checkpoint(model, checkpoint)
        model = model.to(device).eval()

        processor_cfg = OmegaConf.create(
            OmegaConf.to_container(cfg.data.train.processor, resolve=True)
        )
        processor = instantiate(processor_cfg).eval()
        processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats_path)))

        logger.info(
            "Loaded RollingWAM policy | checkpoint=%s | step=%s | config=%s | stats=%s",
            checkpoint,
            checkpoint_step,
            loaded_config or f"task:{task_config}",
            stats_path,
        )
        return cls(
            model=model,
            processor=processor,
            video_size=tuple(cfg.data.train.video_size),
            num_inference_steps=num_inference_steps,
            text_cfg_scale=text_cfg_scale,
            negative_prompt=negative_prompt,
            seed=seed,
            compile_action_infer=compile_action_infer,
            embodiment=embodiment,
            image_keys=image_keys,
            state_key=state_key,
            action_key=action_key,
            concat_multi_camera=cfg.data.train.get("concat_multi_camera"),
            default_instruction=default_instruction,
            fps=fps,
            save_imagined_rollouts=save_imagined_rollouts,
            imagined_dir=imagined_dir,
        )

    def _preprocess_image(
        self,
        image: Any,
        *,
        request_key: str,
        image_meta: Mapping[str, Any],
    ) -> torch.Tensor:
        image_np = np.asarray(image)
        if image_np.dtype != np.uint8:
            raise TypeError(f"{request_key} must be uint8 RGB, got {image_np.dtype}.")
        if image_np.ndim != 3 or image_np.shape[-1] != 3:
            raise ValueError(
                f"{request_key} must be HWC RGB with shape [H,W,3], got {image_np.shape}."
            )

        frame = torch.from_numpy(np.ascontiguousarray(image_np)).permute(2, 0, 1).unsqueeze(0)
        transforms = self.processor.val_transforms
        if isinstance(transforms, Mapping):
            transforms = transforms[image_meta["key"]]
        if transforms is not None:
            for transform in transforms:
                frame = transform(frame)

        expected = (1, *tuple(int(v) for v in image_meta["shape"]))
        if tuple(frame.shape) != expected:
            raise ValueError(
                f"Configured transforms for {request_key} must produce {expected}, "
                f"got {tuple(frame.shape)}."
            )
        return frame

    def _compose_image_views(self, frames: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(frames) == 1:
            return frames[0]
        if self.concat_multi_camera == "horizontal":
            return torch.cat(list(frames), dim=-1)
        if self.concat_multi_camera == "vertical":
            return torch.cat(list(frames), dim=-2)
        if self.concat_multi_camera == "robotwin":
            if len(frames) != 3:
                raise ValueError(
                    "concat_multi_camera='robotwin' requires exactly three image fields."
                )
            top = transforms_F.resize(
                frames[0],
                size=[256, 320],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )
            lower_left = transforms_F.resize(
                frames[1],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )
            lower_right = transforms_F.resize(
                frames[2],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )
            lower = torch.cat([lower_left, lower_right], dim=-1)
            return torch.cat([top, lower], dim=-2)
        raise ValueError(f"Unsupported camera concatenation mode: {self.concat_multi_camera!r}.")

    def _preprocess_images(self, images: Any) -> torch.Tensor:
        if not isinstance(images, Mapping):
            raise TypeError(f"images must be a mapping, got {type(images).__name__}.")
        frames = []
        for request_key, image_meta in zip(self.image_keys, self._image_meta, strict=True):
            if request_key not in images:
                raise KeyError(f"Observation is missing images.{request_key}.")
            frames.append(
                self._preprocess_image(
                    images[request_key],
                    request_key=request_key,
                    image_meta=image_meta,
                )
            )

        frame = self._compose_image_views(frames)
        frame = self._final_resize(frame)
        frame = self._final_crop(frame)
        frame = self._final_normalize(frame)
        if tuple(frame.shape) != (1, 3, *self.video_size):
            raise ValueError(
                f"Final frame must be [1,3,{self.video_size[0]},{self.video_size[1]}], "
                f"got {tuple(frame.shape)}."
            )
        return frame.unsqueeze(2).to(
            device=self.model.device,
            dtype=self.model.torch_dtype,
        )

    def _normalize_state(self, state: Any) -> torch.Tensor:
        state_np = np.asarray(state, dtype=np.float32)
        if state_np.ndim != 1 or state_np.shape[0] != self.state_dim:
            raise ValueError(
                f"{self.state_key} must have shape [{self.state_dim}], got {state_np.shape}."
            )
        if not np.isfinite(state_np).all():
            raise ValueError(f"{self.state_key} contains non-finite values.")

        key = self._state_meta["key"]
        batch = {
            "state": {
                key: torch.from_numpy(np.ascontiguousarray(state_np)).unsqueeze(0)
            }
        }
        batch = self.processor.action_state_transform(batch)
        batch = self.processor.normalizer.forward(batch)
        return batch["state"][key]

    def _denormalize_action(self, action: torch.Tensor) -> np.ndarray:
        if action.ndim != 2 or tuple(action.shape) != (
            int(self.model.actions_per_chunk),
            self.action_dim,
        ):
            raise ValueError(
                "Model action must have shape "
                f"[{self.model.actions_per_chunk},{self.action_dim}], got {tuple(action.shape)}."
            )
        key = self._action_meta["key"]
        normalizer = self.processor.normalizer.normalizers["action"][key]
        action_np = normalizer.backward(
            action.unsqueeze(0).to(device="cpu", dtype=torch.float32)
        )[0].numpy()
        if not np.isfinite(action_np).all():
            raise ValueError("Model produced non-finite actions.")
        return np.asarray(action_np, dtype=np.float32)

    def _resolve_instruction(self, obs: Mapping[str, Any]) -> str:
        instruction = obs.get("text", self.default_instruction)
        if instruction is None or (isinstance(instruction, str) and not instruction.strip()):
            instruction = self.default_instruction
        if not isinstance(instruction, str):
            raise TypeError(f"text must be a string, got {type(instruction).__name__}.")
        instruction = instruction.strip()
        if not instruction:
            raise ValueError(
                "A non-empty task instruction is required in request['text'] or "
                "via --default-instruction."
            )
        return instruction

    def _validate_embodiment(self, obs: Mapping[str, Any]) -> None:
        requested = obs.get("embodiment_tag")
        if requested is not None and str(requested).lower() != self.embodiment.lower():
            raise ValueError(
                f"This server only hosts {self.embodiment!r}, got embodiment_tag={requested!r}."
            )

    @torch.inference_mode()
    def infer(self, obs: Mapping[str, Any]) -> dict[str, np.ndarray]:
        """Infer one action chunk from the latest observation."""
        if not isinstance(obs, Mapping):
            raise TypeError(f"Observation must be a mapping, got {type(obs).__name__}.")
        with self._lock:
            self._validate_embodiment(obs)
            try:
                images = obs["images"]
                state = obs["states"][self.state_key]
            except (KeyError, TypeError) as exc:
                raise KeyError(
                    f"Observation must contain images and states.{self.state_key}."
                ) from exc

            instruction = self._resolve_instruction(obs)
            if self._active_instruction is not None and instruction != self._active_instruction:
                logger.info("Instruction changed; resetting RollingWAM stream state.")
                self._reset_unlocked()

            new_frames = self._preprocess_images(images)
            proprio = self._normalize_state(state)
            prompt = DEFAULT_PROMPT.format(task=instruction)
            prediction = self.model.rolling_act(
                new_frames=new_frames,
                prompt=prompt,
                proprio=proprio,
                negative_prompt=self.negative_prompt,
                text_cfg_scale=self.text_cfg_scale,
                seed=self.seed,
                num_inference_steps=self.num_inference_steps,
                compile_action_infer=self.compile_action_infer,
            )
            self._active_instruction = instruction
            action = self._denormalize_action(prediction["action"])
            if self.save_imagined_rollouts:
                if prediction["video"] is None:
                    logger.warning("Imagined video generation stopped; finalizing recording and continuing action inference.")
                    self.save_imagined_rollouts = False
                    self._close_imagined_rollout()
                else:
                    self._record_imagined_chunk(new_frames, prediction["video"])
            return {self.action_key: action}

    def _disable_imagined_recording(self) -> None:
        logger.exception("Imagined rollout recording failed; disabling recording and continuing action inference.")
        self.save_imagined_rollouts = False
        self._close_imagined_rollout()
        # A failed VAE decode may retain intermediate tensors until its next call.
        try:
            self.model.vae.model.clear_cache()
        except Exception:
            logger.debug("Could not clear VAE caches after recording failure", exc_info=True)

    def _record_imagined_chunk(self, new_frames: torch.Tensor, video_latents: torch.Tensor) -> None:
        """Append each observation-conditioned prediction to the session's MP4.

        Decode with the current observation as context, then append only future
        frames after the first call. This bounds memory without retaining VAE
        caches across inference calls or accumulating the session's latents.
        """
        try:
            # The emitted front is a view into the rolling window's storage.
            chunk = video_latents.detach().to(device="cpu", copy=True)
            # Encoding is deterministic and happens after normal action inference.
            anchor = self.model._encode_video_latents(
                new_frames.to(device=self.model.device, dtype=self.model.torch_dtype)
            ).detach().to(device="cpu", copy=True)
            stream = torch.cat([anchor, chunk], dim=2)
            frames = self.model._decode_latents(stream)
            expected = 1 + chunk.shape[2] * int(self.model.vae.temporal_downsample_factor)
            if len(frames) != expected:
                raise ValueError(f"Expected {expected} imagined frames, got {len(frames)}.")
            if self._imagined_writer is None:
                self._imagined_path = self.imagined_dir / f"session{self._imagined_session:04d}.mp4"
                self._imagined_writer = imageio.get_writer(
                    str(self._imagined_path), fps=self._imagined_fps,
                    codec="libx264", format="FFMPEG", pixelformat="yuv420p",
                )
                logger.info("Recording imagined rollout | %s", self._imagined_path)
            else:
                frames = frames[1:]
            for frame in frames:
                self._imagined_writer.append_data(np.asarray(frame.convert("RGB")))
            self._imagined_chunks += 1
        except Exception:
            self._disable_imagined_recording()

    def _close_imagined_rollout(self) -> None:
        """Finalize the current MP4; callers hold the policy lock."""
        writer = self._imagined_writer
        video_path = self._imagined_path
        chunks = self._imagined_chunks
        self._imagined_writer = None
        self._imagined_path = None
        self._imagined_chunks = 0
        if writer is None:
            return
        try:
            writer.close()
            logger.info("Saved imagined rollout | %s | chunks=%d | instruction=%s",
                        video_path, chunks, self._active_instruction)
        except Exception:
            logger.exception("Could not finalize imagined rollout %s; disabling recording", video_path)
            self.save_imagined_rollouts = False

    def _reset_unlocked(self) -> None:
        self._close_imagined_rollout()
        self._imagined_session += 1
        self.model.rolling_reset()
        self._active_instruction = None

    def reset(self) -> None:
        """Clear all rolling state. Call at every episode boundary."""
        with self._lock:
            self._reset_unlocked()

    def server_metadata(self) -> dict[str, Any]:
        horizon = int(self.model.actions_per_chunk)
        return {
            "embodiments": {
                self.embodiment: {
                    "image_keys": list(self.image_keys),
                    "state_keys": {self.state_key: self.state_dim},
                    "action_keys": {self.action_key: self.action_dim},
                    "action_horizon": horizon,
                }
            },
            "default_embodiment": self.embodiment,
            "image": {"dtype": "uint8", "layout": "HWC", "channels": "RGB"},
            "state": {"dtype": "float32"},
            "action": {
                "dtype": "float32",
                "shape": "(action_horizon, dim_per_key)",
                "space": "unnormalized",
            },
            "control": {
                "fps": self.fps,
                "execute_horizon": horizon,
                "replan_after_actions": horizon,
            },
        }
