from typing import Any, Optional

import torch

from rollingwam.utils.logging_config import get_logger

from .wam import WAM

logger = get_logger(__name__)


class RollingWAM(WAM):
    """MoT world model with video/action experts in rolling window style."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.configure_rolling()

    def configure_rolling(
        self,
        window_blocks: int = 4,
        chunk_latents: int = 1,
        actions_per_chunk: int = 16,
        cross_chunk_a2a_attn: bool = False,
        init_schedule_prob: float = 0.0,
    ):
        for a, b in (
            (self.train_video_scheduler, self.train_action_scheduler),
            (self.infer_video_scheduler, self.infer_action_scheduler),
            (self.train_video_scheduler, self.infer_video_scheduler),
        ):
            if a.shift != b.shift or a.num_train_timesteps != b.num_train_timesteps:
                raise ValueError(
                    "RollingWAM requires identical schedulers across video/action and "
                    f"train/infer (shift, num_train_timesteps); got ({a.shift}, "
                    f"{a.num_train_timesteps}) vs ({b.shift}, {b.num_train_timesteps})."
                )

        if window_blocks < 1:
            raise ValueError(f"`window_blocks` must be >= 1, got {window_blocks}")
        if chunk_latents < 1:
            raise ValueError(f"`chunk_latents` must be >= 1, got {chunk_latents}")
        if actions_per_chunk < 1:
            raise ValueError(f"`actions_per_chunk` must be >= 1, got {actions_per_chunk}")
        if not isinstance(cross_chunk_a2a_attn, bool):
            raise ValueError(
                "`cross_chunk_a2a_attn` must be bool, "
                f"got {type(cross_chunk_a2a_attn).__name__}."
            )
        if not 0.0 <= init_schedule_prob <= 1.0:
            raise ValueError(f"`init_schedule_prob` must be in [0, 1], got {init_schedule_prob}")

        self.window_blocks = int(window_blocks)
        self.chunk_latents = int(chunk_latents)
        self.actions_per_chunk = int(actions_per_chunk)
        self.cross_chunk_a2a_attn = cross_chunk_a2a_attn
        self.init_schedule_prob = float(init_schedule_prob)
        self.rolling_reset()
        return self

    @classmethod
    def from_wan22_pretrained(cls, rolling: dict | None = None, **kwargs):
        video_dit_config = kwargs.get("video_dit_config", None)
        if not isinstance(video_dit_config, dict):
            raise ValueError("`video_dit_config` must be provided as dict for RollingWAM.")
        if bool(video_dit_config.get("action_conditioned", False)):
            raise ValueError("RollingWAM requires `video_dit_config['action_conditioned']=false`.")
        if video_dit_config.get("video_attention_mask_mode") != "bidirectional":
            raise ValueError(
                "RollingWAM requires `video_dit_config['video_attention_mask_mode']='bidirectional'` "
                "(the rolling mask is built by the model, not the video expert)."
            )
        rolling = cls.normalize_rolling_config({} if rolling is None else rolling)
        model = super().from_wan22_pretrained(**kwargs)
        return model.configure_rolling(**rolling)

    ROLLING_KEYS = (
        "window_blocks", "chunk_latents", "actions_per_chunk",
        "cross_chunk_a2a_attn", "init_schedule_prob",
    )
    ROLLING_LEGACY_DEFAULTS = {
        # Every checkpoint written before this option existed used same-chunk A2A.
        "cross_chunk_a2a_attn": False,
    }

    @classmethod
    def normalize_rolling_config(cls, config: dict[str, Any]) -> dict[str, Any]:
        """Read historical configuration without enabling unsupported behavior.

        Older saved configurations can contain inactive experimental metadata.
        Only scalar false, zero, or null entries may be discarded safely.
        """
        if not isinstance(config, dict):
            raise ValueError(
                "Rolling config must be a dict, "
                f"got {type(config).__name__}."
            )
        extra = set(config) - set(cls.ROLLING_KEYS)
        active = {
            key: config[key]
            for key in extra
            if config[key] is not None
            and not (
                isinstance(config[key], (bool, int, float)) and config[key] == 0
            )
        }
        if active:
            raise ValueError(
                "This configuration requires unsupported rolling behavior: "
                f"{active}. The release supports standard RollingWAM checkpoints."
            )
        if extra:
            logger.warning("Ignoring inactive historical rolling metadata: %s", sorted(extra))
        return {key: value for key, value in config.items() if key in cls.ROLLING_KEYS}

    def get_rolling_config(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in self.ROLLING_KEYS}

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "mot": self.mot.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
            "rolling": self.get_rolling_config(),
            "scheduler": {
                "shift": self.train_video_scheduler.shift,
                "num_train_timesteps": self.train_video_scheduler.num_train_timesteps,
            },
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        payload = super().load_checkpoint(path, optimizer=optimizer)

        saved_sched = payload.get("scheduler")
        if saved_sched is not None:
            cur = self.train_video_scheduler
            if (saved_sched.get("shift") != cur.shift
                    or saved_sched.get("num_train_timesteps") != cur.num_train_timesteps):
                raise ValueError(
                    f"Scheduler mismatch: checkpoint trained with {saved_sched}, yaml has "
                    f"shift={cur.shift}, num_train_timesteps={cur.num_train_timesteps}. "
                    "The rolling schedule is defined by the shift; fix the scheduler yaml."
                )

        saved = payload.get("rolling")
        if saved is None:
            logger.warning(
                "Checkpoint has no rolling config (legacy/base checkpoint); keeping the "
                "current yaml rolling settings — verify they match how it was trained."
            )
            return payload

        expected_keys = set(self.ROLLING_KEYS)
        saved = self.normalize_rolling_config(saved)
        missing = expected_keys - set(saved)
        if missing:
            missing_values = {
                key: self.ROLLING_LEGACY_DEFAULTS.get(key, getattr(self, key))
                for key in missing
            }
            logger.warning(
                "Checkpoint rolling config predates %s; adopting compatible values: %s",
                sorted(missing),
                {key: missing_values[key] for key in sorted(missing)},
            )
            saved = {**missing_values, **saved}
        current = self.get_rolling_config()
        diff = {
            key: (current[key], saved[key])
            for key in self.ROLLING_KEYS
            if current[key] != saved[key]
        }
        if diff:
            logger.warning("Applying checkpoint rolling config over yaml: %s", diff)
        self.configure_rolling(**saved)
        return payload

    # ------------------------------------------------------------------ ladder

    def _rolling_ladder(
        self, num_inference_steps: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """S-rung schedule from the video inference scheduler.
        Returns (timesteps [S], deltas [S]); rung 0 = noisiest, rung S-1 = cleanest."""
        return self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=device,
            dtype=dtype,
        )

    # ------------------------------------------------------------------ mask

    @torch.no_grad()
    def _build_rolling_attention_mask(
        self,
        win_chunks: int,
        tokens_per_frame: int,
        actions_per_chunk: int,
        device: torch.device,
    ) -> torch.Tensor:
        video_frames = 1 + win_chunks * self.chunk_latents
        video_seq_len = video_frames * tokens_per_frame
        action_seq_len = win_chunks * actions_per_chunk
        total = video_seq_len + action_seq_len

        mask = torch.zeros((total, total), dtype=torch.bool, device=device)
        mask[:video_seq_len, :video_seq_len] = True
        mask[:tokens_per_frame, tokens_per_frame:video_seq_len] = False
        mask[video_seq_len:, :video_seq_len] = True
        if self.cross_chunk_a2a_attn:
            mask[video_seq_len:, video_seq_len:] = True
        else:
            a_chunk = torch.arange(win_chunks, device=device).repeat_interleave(actions_per_chunk)
            mask[video_seq_len:, video_seq_len:] = (
                a_chunk.view(-1, 1) == a_chunk.view(1, -1)
            )
        return mask

    # ------------------------------------------------------------------ training

    def _sample_init_schedule(self, batch_size: int) -> torch.Tensor:
        if batch_size < 1:
            raise ValueError(f"`batch_size` must be >= 1, got {batch_size}")
        return torch.rand((batch_size,)) < self.init_schedule_prob

    def training_loss(self, sample, tiled: bool = False):
        video = sample.get("video")
        if not isinstance(video, torch.Tensor) or video.ndim < 1:
            raise ValueError("`sample['video']` must be a batched tensor.")
        batch_size = int(video.shape[0])
        W = self.window_blocks
        if self.dit.training:
            init_cpu = self._sample_init_schedule(batch_size)
        else:
            # deterministic val: steady layout at the slide-start state (t = 1)
            init_cpu = torch.zeros(batch_size, dtype=torch.bool)

        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]

        batch_size, _, latent_t = input_latents.shape[:3]
        nfpb = self.chunk_latents
        total_chunks = (latent_t - 1) // nfpb
        if (latent_t - 1) % nfpb != 0 or total_chunks != W:
            raise ValueError(
                f"RollingWAM expects 1 + W*chunk_latents = {1 + W * nfpb} latent frames "
                f"(W={W}, chunk_latents={nfpb}), got {latent_t}. Set data num_frames accordingly."
            )
        if action.shape[1] % total_chunks != 0:
            raise ValueError(
                f"Action horizon ({action.shape[1]}) must be divisible by W chunks ({total_chunks})."
            )
        aspc = action.shape[1] // total_chunks
        if aspc != self.actions_per_chunk:
            raise ValueError(
                f"Data supplies {aspc} actions per chunk but `actions_per_chunk={self.actions_per_chunk}`; "
                f"streaming inference relies on this being fixed."
            )

        device, dtype = input_latents.device, input_latents.dtype
        init = init_cpu.to(device=device)
        n_steps = float(self.train_video_scheduler.num_train_timesteps)

        if self.dit.training:
            t_global = torch.rand((batch_size, 1), device=device)
        else:
            t_global = torch.ones((batch_size, 1), device=device)
        slots = torch.arange(W, device=device, dtype=torch.float32).view(1, W)
        u_steady = (slots + t_global) / W
        u_init = (slots / W + t_global).clamp(max=1.0)
        u_chunk = torch.where(init.view(-1, 1), u_init, u_steady)
        sch = self.train_video_scheduler
        sigma_chunk = sch._phi(u_chunk, sch.shift)
        t_window_chunk = sigma_chunk * n_steps

        window_latents = input_latents[:, :, 1:]

        noise_video = torch.randn_like(window_latents)
        t_window_frame = t_window_chunk.repeat_interleave(nfpb, dim=1)
        sigma_video = (t_window_frame / n_steps).to(dtype).view(batch_size, 1, -1, 1, 1)
        noisy_window_latents = (
            (1 - sigma_video) * window_latents + sigma_video * noise_video
        )
        target_video = noise_video - window_latents

        noisy_latents = torch.cat(
            [input_latents[:, :, :1], noisy_window_latents],
            dim=2,
        )
        timestep_video = torch.cat(
            [
                torch.zeros((batch_size, 1), dtype=torch.float32, device=device),
                t_window_frame,
            ],
            dim=1,
        )

        window_action = action
        window_action_is_pad = action_is_pad

        t_window_action = t_window_chunk.repeat_interleave(aspc, dim=1)
        noise_action = torch.randn_like(window_action)
        sigma_action = (t_window_action / n_steps).to(dtype).unsqueeze(-1)
        noisy_window_action = (1 - sigma_action) * window_action + sigma_action * noise_action
        target_action = noise_action - window_action

        action_tokens = noisy_window_action
        timestep_action = t_window_action

        patch_h, patch_w = self.video_expert.patch_size[1:]
        tokens_per_frame = (
            (noisy_latents.shape[3] // patch_h) * (noisy_latents.shape[4] // patch_w)
        )
        attention_mask = self._build_rolling_attention_mask(
            win_chunks=W,
            tokens_per_frame=tokens_per_frame,
            actions_per_chunk=aspc,
            device=device,
        )
        pred_video, pred_action = self._joint_denoise_core(
            latents_video=noisy_latents,
            latents_action=action_tokens,
            timestep_video=timestep_video,
            timestep_action=timestep_action,
            context=context,
            context_mask=context_mask,
            attention_mask=attention_mask,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )

        pred_w = pred_video[:, :, 1:]
        video_loss_frame = torch.nn.functional.mse_loss(
            pred_w.float(), target_video.float(), reduction="none"
        ).mean(dim=(1, 3, 4))

        video_weight = self.train_video_scheduler.training_weight(
            t_window_frame.reshape(-1)
        ).reshape(batch_size, -1).to(video_loss_frame.device, dtype=video_loss_frame.dtype)
        video_weight = video_weight.clamp(min=0.05)

        if image_is_pad is not None:
            factor = int(self.vae.temporal_downsample_factor)
            latent_is_pad = image_is_pad[:, 1:].view(batch_size, -1, factor).all(dim=2)
            window_valid = (~latent_is_pad).to(video_loss_frame.dtype)
        else:
            window_valid = torch.ones_like(video_loss_frame)
        valid_sum = window_valid.sum(dim=1).clamp(min=1.0)
        schedule_active = (~init.view(-1, 1)) | (u_chunk < 1.0)
        video_loss_mask = window_valid * schedule_active.repeat_interleave(
            nfpb, dim=1
        ).to(window_valid.dtype)

        loss_video = (
            (video_loss_frame * video_weight * video_loss_mask).sum(dim=1) / valid_sum
        ).mean()

        action_loss_token = torch.nn.functional.mse_loss(
            pred_action.float(), target_action.float(), reduction="none"
        ).mean(dim=2)

        action_weight = self.train_action_scheduler.training_weight(
            t_window_action.reshape(-1)
        ).reshape(batch_size, -1).to(action_loss_token.device, dtype=action_loss_token.dtype)
        action_weight = action_weight.clamp(min=0.05)

        if window_action_is_pad is not None:
            action_valid = (~window_action_is_pad).to(action_loss_token.dtype)
        else:
            action_valid = torch.ones_like(action_loss_token)
        valid_sum = action_valid.sum(dim=1).clamp(min=1.0)
        action_loss_mask = action_valid * schedule_active.repeat_interleave(
            aspc, dim=1
        ).to(action_valid.dtype)

        loss_action = (
            (action_loss_token * action_weight * action_loss_mask).sum(dim=1) / valid_sum
        ).mean()

        loss_total = self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action
        loss_dict = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
        }
        return loss_total, loss_dict

    # ------------------------------------------------------------------ rolling inference

    def rolling_reset(self):
        """Clear streaming state (call at episode start)."""
        self._window_latents: Optional[torch.Tensor] = None   # [1, z, win*nfpb, h, w]
        self._window_action: Optional[torch.Tensor] = None    # [1, win*aspc, action_dim]
        self._rungs: list[int] = []
        self._stream_steps: Optional[int] = None               # S locked for the episode
        self._push_count: int = 0
        self._cached_context: Optional[tuple] = None
        self._cached_negative: Optional[tuple] = None

    def _push_noise_chunk(
        self, z: int, latent_h: int, latent_w: int, aspc: int, seed: Optional[int],
    ):
        """Append a pure-noise chunk at the back of the window, rung 0.
        Deterministic per-push seed keeps CFG ranks and reruns identical."""
        gen = None
        if seed is not None:
            gen = torch.Generator(device="cpu").manual_seed(seed + self._push_count)
        self._push_count += 1
        v = torch.randn((1, z, self.chunk_latents, latent_h, latent_w), generator=gen).to(
            device=self.device, dtype=self.torch_dtype
        )
        a = torch.randn((1, aspc, self.action_expert.action_dim), generator=gen).to(
            device=self.device, dtype=self.torch_dtype
        )
        if self._window_latents is None or self._window_latents.shape[2] == 0:
            self._window_latents = v
        else:
            self._window_latents = torch.cat([self._window_latents, v], dim=2)
        if self._window_action is None or self._window_action.shape[1] == 0:
            self._window_action = a
        else:
            self._window_action = torch.cat([self._window_action, a], dim=1)
        self._rungs.append(0)

    def _pop_front_chunk(self, aspc: int) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        nfpb = self.chunk_latents
        front = None
        if self._window_latents is not None:
            front = self._window_latents[:, :, :nfpb]
            self._window_latents = self._window_latents[:, :, nfpb:]
        act = self._window_action[:, :aspc]
        self._window_action = self._window_action[:, aspc:]
        self._rungs = self._rungs[1:]
        return front, act

    @torch.no_grad()
    def _window_pass(
        self,
        anchor_latent: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        ladder_t: torch.Tensor,
        ladder_delta: torch.Tensor,
        aspc: int,
        text_cfg_scale: float = 1.0,
        negative_context: Optional[torch.Tensor] = None,
        negative_context_mask: Optional[torch.Tensor] = None,
        advance: Optional[list] = None,
        attention_mask: Optional[torch.Tensor] = None,
        compile_action_infer: bool = False,
    ):
        """One denoise pass over the window against the latest-observation anchor.
        `advance[j]=False` freezes chunk j (boundary init phase: clipped chunks stay pure noise)."""
        nfpb = self.chunk_latents
        win = len(self._rungs)
        if anchor_latent.shape[2] != 1:
            raise ValueError(
                f"`anchor_latent` must contain one latent frame, got {anchor_latent.shape[2]}."
            )

        adv = [True] * win if advance is None else advance

        latents = torch.cat([anchor_latent, self._window_latents], dim=2)
        rungs = torch.tensor(self._rungs, device=self.device)
        t_chunk = ladder_t[rungs].to(torch.float32)                              # [win]
        timestep_video = torch.zeros((1, latents.shape[2]), dtype=torch.float32, device=self.device)
        timestep_video[0, 1:] = t_chunk.repeat_interleave(nfpb)
        t_window_action = t_chunk.repeat_interleave(aspc).unsqueeze(0)           # [1, win*aspc]

        if attention_mask is None:
            patch_h, patch_w = self.video_expert.patch_size[1:]
            attention_mask = self._build_rolling_attention_mask(
                win_chunks=win,
                tokens_per_frame=(latents.shape[3] // patch_h) * (latents.shape[4] // patch_w),
                actions_per_chunk=aspc,
                device=self.device,
            )
        joint_denoise_core = self._get_joint_denoise_core(compile_action_infer)

        def predict(ctx, ctx_mask):
            if compile_action_infer:
                torch.compiler.cudagraph_mark_step_begin()
            return joint_denoise_core(
                latents_video=latents,
                latents_action=self._window_action,
                timestep_video=timestep_video,
                timestep_action=t_window_action,
                context=ctx,
                context_mask=ctx_mask,
                attention_mask=attention_mask,
                fuse_vae_embedding_in_latents=bool(
                    getattr(self.video_expert, "fuse_vae_embedding_in_latents", False)
                ),
            )

        pred_video, pred_action = predict(context, context_mask)
        if text_cfg_scale != 1.0 and negative_context is not None:
            if compile_action_infer:
                # The negative pass may replay into the same CUDA Graph output buffers.
                pred_video, pred_action = pred_video.clone(), pred_action.clone()
            pred_video_neg, _ = predict(negative_context, negative_context_mask)
            pred_video = pred_video_neg + text_cfg_scale * (pred_video - pred_video_neg)
            # action keeps the conditional prediction

        pred_window = pred_video[:, :, 1:]
        for j, rung in enumerate(self._rungs):
            if adv[j]:
                block = slice(j * nfpb, (j + 1) * nfpb)
                self._window_latents[:, :, block] += pred_window[:, :, block] * ladder_delta[rung]

        for j, rung in enumerate(self._rungs):
            if adv[j]:
                block = slice(j * aspc, (j + 1) * aspc)
                self._window_action[:, block] += pred_action[:, block] * ladder_delta[rung]
        self._rungs = [r + 1 if a else r for r, a in zip(self._rungs, adv)]

    @torch.no_grad()
    def rolling_act(
        self,
        new_frames: torch.Tensor,
        prompt: Optional[str] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        seed: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        compile_action_infer: bool = False,
        return_video: bool = False,
    ) -> dict[str, Any]:
        """Roll one action chunk and its video latent from the latest observation.

        Video generation is intrinsic to rolling inference. ``return_video`` is
        accepted for compatibility; the emitted video latent is always returned.
        """
        # Deployment normally sets eval mode once when the model is loaded. Avoid
        # recursively traversing the full module tree again on every replan.
        if self.training:
            self.eval()
        if (
            new_frames.ndim != 5
            or new_frames.shape[0] != 1
            or new_frames.shape[1] != 3
            or new_frames.shape[2] != 1
        ):
            raise ValueError(
                f"`new_frames` must be one latest frame [1, 3, 1, H, W], got {tuple(new_frames.shape)}"
            )

        first_call = self._window_action is None
        W = self.window_blocks
        if num_inference_steps is None:
            raise ValueError("`num_inference_steps` is required (inference-only knob, not model config)")
        S = int(num_inference_steps)
        if S % W != 0:
            raise ValueError(f"num_inference_steps ({S}) must be divisible by window_blocks ({W})")
        if self._stream_steps is None:
            self._stream_steps = S
        elif S != self._stream_steps:
            raise ValueError(f"num_inference_steps changed mid-stream: {self._stream_steps} -> {S}")
        sub = S // W

        if prompt is not None:
            if self._cached_context is None or self._cached_context[0] != prompt:
                self._cached_context = (prompt, self.encode_prompt(prompt))
            context, context_mask = self._cached_context[1]
        if context is None or context_mask is None:
            raise ValueError("Either `prompt` or `context`+`context_mask` must be provided.")
        context = context.to(device=self.device, dtype=self.torch_dtype)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool)
        if proprio is not None:
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio.to(device=self.device, dtype=self.torch_dtype),
            )
        negative_context = negative_context_mask = None
        if text_cfg_scale != 1.0:
            if self._cached_negative is None:
                self._cached_negative = self.encode_prompt(negative_prompt or "")
            negative_context, negative_context_mask = self._cached_negative
            if proprio is not None:
                negative_context, negative_context_mask = self._append_proprio_to_context(
                    context=negative_context,
                    context_mask=negative_context_mask,
                    proprio=proprio.to(device=self.device, dtype=self.torch_dtype),
                )

        anchor_latent = self._encode_video_latents(
            new_frames.to(device=self.device, dtype=self.torch_dtype)
        )
        z, latent_h, latent_w = (
            anchor_latent.shape[1],
            anchor_latent.shape[3],
            anchor_latent.shape[4],
        )
        aspc = self.actions_per_chunk
        ladder_t, ladder_delta = self._rolling_ladder(S, self.device, torch.float32)
        patch_h, patch_w = self.video_expert.patch_size[1:]
        attention_mask = self._build_rolling_attention_mask(
            win_chunks=W,
            tokens_per_frame=(latent_h // patch_h) * (latent_w // patch_w),
            actions_per_chunk=aspc,
            device=self.device,
        )

        def window_pass(advance=None):
            self._window_pass(
                anchor_latent, context, context_mask, ladder_t, ladder_delta, aspc,
                text_cfg_scale, negative_context, negative_context_mask,
                advance=advance, attention_mask=attention_mask,
                compile_action_infer=compile_action_infer,
            )

        if first_call:
            # boundary init phase (t^init): full window of pure noise; chunk j stays
            # clipped at sigma=1 until pass j*sub, then advances one rung per pass
            for _ in range(W):
                self._push_noise_chunk(z, latent_h, latent_w, aspc, seed)
            for p in range(S):
                window_pass(advance=[p >= j * sub for j in range(W)])
        else:
            self._push_noise_chunk(z, latent_h, latent_w, aspc, seed)
            for _ in range(sub):
                window_pass()

        video_front, action_front = self._pop_front_chunk(aspc)
        return {
            "action": action_front[0].detach().to(device="cpu", dtype=torch.float32),
            "video": None if video_front is None else video_front.detach(),
        }

    # ------------------------------------------------------------------ open-loop eval

    @torch.no_grad()
    def infer_joint(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        action: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: Optional[int] = None,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        compile_action_infer: bool = False,
        **_: Any,
    ) -> dict[str, Any]:
        """Open-loop rollout, feeding each emitted video chunk back as context."""
        del action, sigma_shift, rand_device, tiled
        self.eval()
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)

        nfpb = self.chunk_latents
        latent_t = (num_video_frames - 1) // int(self.vae.temporal_downsample_factor) + 1
        if (latent_t - 1) % nfpb != 0:
            raise ValueError(f"num_video_frames gives {latent_t} latents, not 1 + k*chunk_latents")
        num_chunks = (latent_t - 1) // nfpb

        if prompt is not None:
            context, context_mask = self.encode_prompt(prompt)
        if context is not None and context.ndim == 2:
            context = context.unsqueeze(0)
        if context_mask is not None and context_mask.ndim == 1:
            context_mask = context_mask.unsqueeze(0)

        if proprio is not None:
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 3:
                if proprio.shape[0] != 1:
                    raise ValueError(f"`proprio` batch must be 1, got {tuple(proprio.shape)}")
                proprio = proprio[0]
            if proprio.ndim != 2:
                raise ValueError(f"`proprio` must be [d], [1,d], [T,d] or [1,T,d], got {tuple(proprio.shape)}")

        self.rolling_reset()
        emitted_video: list[torch.Tensor] = []
        emitted_action: list[torch.Tensor] = []
        anchor_latent = self._encode_input_image_latents_tensor(input_image=input_image)
        frames = input_image.unsqueeze(2)  # [1, 3, 1, H, W]
        for chunk_index in range(num_chunks):
            chunk_proprio = None
            if proprio is not None:
                step = min(chunk_index * self.actions_per_chunk, proprio.shape[0] - 1)
                chunk_proprio = proprio[step]

            out = self.rolling_act(
                new_frames=frames,
                context=context,
                context_mask=context_mask,
                proprio=chunk_proprio,
                negative_prompt=negative_prompt,
                text_cfg_scale=text_cfg_scale,
                seed=seed,
                num_inference_steps=num_inference_steps,
                compile_action_infer=compile_action_infer,
                return_video=True,
            )
            if out["video"] is None:
                self.rolling_reset()
                raise RuntimeError("Imagined-video generation failed during infer_joint; see the logged exception.")
            emitted_action.append(out["action"])
            emitted_video.append(out["video"])

            if chunk_index + 1 == num_chunks:
                break

            stream = torch.cat([anchor_latent] + emitted_video, dim=2)
            decoded = self._decode_latents_tensor(stream)
            frames = decoded[:, :, -1:]
        self.rolling_reset()

        video_latents = torch.cat([anchor_latent] + emitted_video, dim=2)
        video = self._decode_latents(video_latents)
        return {
            "video": video,
            "action": torch.cat(emitted_action, dim=0)[:action_horizon],
        }

    @torch.no_grad()
    def _decode_latents_tensor(self, latents: torch.Tensor) -> torch.Tensor:
        frames = self.vae.decode(latents.to(dtype=self.torch_dtype), device=self.device)
        return frames.clamp(-1, 1)
