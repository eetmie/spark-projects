"""Excavator pi0.5 TrainConfigs, registered into OpenPI at runtime (no OpenPI fork).

Dataset: `$HF_LEROBOT_HOME/$KAIVURI_DATASET` (default digging_native_640_simple), a LeRobot
v2.1 set written from the raw native sessions by `vla_common.dataset.from_native` (or the
board exporter + `vla_common.dataset.to_v21`). Norm stats are per config and dataset.
Keys: observation.images.{cam1,cam2} (IR, gray repeated to 3 channels), observation.state =
[lift, tilt, scoop] deg, action = [slew, lift, tilt, scoop(, trackL, trackR)], task -> prompt.

`discrete_state_input=True` (decided 2026-10-16): pi0.5 has no continuous state input,
so the joint angles reach the model only as quantile-normalized 256-bin integers in the
prompt ("Task: ..., State: 131 87 200;\\nAction: "). `False` would drop them entirely.
The exporter and the C++ runtime still implement only the fixed-prompt pi05_libero
contract and must build this prompt per step.
"""

import dataclasses
import os
import pathlib
from typing import ClassVar

import numpy as np
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.policies.libero_policy import _parse_image
from openpi.training import config as _config
from openpi.training import optimizer as _optimizer
from openpi.training import weight_loaders

import rtc_model

PI05_BASE = "gs://openpi-assets/checkpoints/pi05_base/params"
DATASET = os.environ.get("KAIVURI_DATASET", "digging_native_640_simple")
CAMERAS = ("base_0_rgb", "left_wrist_0_rgb")  # the third slot is a masked zero picture
# Prompt tokens a batch is padded to. OpenPI pads pi0.5 prompts to 200; ours have 30-32 ("Task: ...,
# State: 131 87 200;\nAction: "). Padding is masked, so this changes the speed only. A longer prompt
# would be cut short: check_prompt_length stops that before training starts.
PROMPT_TOKENS = 48


@dataclasses.dataclass(frozen=True)
class ExcavatorInputs(_transforms.DataTransformFn):
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        cam1 = _parse_image(data["observation/cam1"])
        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": cam1,
                "left_wrist_0_rgb": _parse_image(data["observation/cam2"]),
                "right_wrist_0_rgb": np.zeros_like(cam1),
            },
            "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.False_},
        }
        if "actions" in data:
            inputs["actions"] = data["actions"]
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class ExcavatorOutputs(_transforms.DataTransformFn):
    action_dim: int = 4

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, : self.action_dim])}


@dataclasses.dataclass(frozen=True)
class RequireBlackBars(_transforms.DataTransformFn):
    """With `image_token_rows` the model never sees the other rows of patches: refuse pictures that have
    anything but padding there (another aspect ratio than 4:3)."""

    rows: tuple[int, int]

    def __call__(self, data: dict) -> dict:
        first, end = (14 * r for r in self.rows)
        for name in CAMERAS:
            image = np.asarray(data["image"][name])
            if image.dtype != np.uint8 or image.shape != (224, 224, 3) or image[:first].any() or image[end:].any():
                raise ValueError(f"{name}: {image.dtype} {image.shape} has more than padding outside rows {first}-{end - 1}")
        return data


@dataclasses.dataclass(frozen=True)
class ExcavatorDataConfig(_config.DataConfigFactory):
    action_dim: int = 4
    state_names: ClassVar[tuple[str, ...]] = ("lift", "tilt", "scoop")

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        repack = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/cam1": "observation.images.cam1",
                        "observation/cam2": "observation.images.cam2",
                        "observation/state": "observation.state",
                        "actions": "action",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[ExcavatorInputs(model_type=model_config.model_type)],
            outputs=[ExcavatorOutputs(action_dim=self.action_dim)],
        )
        model_transforms = _config.ModelTransformFactory()(model_config)
        if rows := getattr(model_config, "image_token_rows", None):
            model_transforms = model_transforms.push(inputs=[RequireBlackBars(tuple(rows))])
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=("action",),
        )


def _excavator(name: str, model, **overrides) -> _config.TrainConfig:
    kw = dict(
        name=name,
        model=model,
        data=ExcavatorDataConfig(
            repo_id=DATASET,
            base_config=_config.DataConfig(prompt_from_task=True),
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000, peak_lr=5e-5, decay_steps=30_000, decay_lr=5e-6
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        # OpenPI's default. The saved params are the EMA copy. Fits on the Spark with the
        # cuda_async allocator (spark_env.py): 72 GB device, >= 14 GB free during saves at batch 32.
        # --ema-decay None turns it off.
        ema_decay=0.99,
        weight_loader=weight_loaders.CheckpointWeightLoader(PI05_BASE),
        num_train_steps=30_000,
        keep_period=None,
        wandb_enabled=False,
    )
    kw.update(overrides)
    return _config.TrainConfig(**kw)


RTC = rtc_model.Pi0RTCConfig(
    pi05=True, action_horizon=50, discrete_state_input=True, rtc_max_delay=20, max_token_len=PROMPT_TOKENS, used_images=CAMERAS
)

CONFIGS = [
    _excavator("pi05_excavator", pi0_config.Pi0Config(pi05=True, action_horizon=50, discrete_state_input=True)),
    # Training-time RTC (rtc_model.py). Same parameters as pi05_excavator, so it starts from
    # pi05_base or from a plain excavator checkpoint (--weight-loader.params-path). Its norm
    # stats live under its own config name: run norm-stats for it once.
    _excavator("pi05_excavator_rtc", RTC),
    # The same without the black bars above and below the 4:3 pictures in the language model's prefix:
    # 192 instead of 256 tokens per camera. A tenth of the training pictures is darkened (the real room's light changes). The exporter reads the rows from here; the robot's runtime must support `image_tokens`.
    _excavator("pi05_excavator_rtc192", dataclasses.replace(RTC, image_token_rows=(2, 14), dark_share=0.1)),
    # The same with the front height map in the arm camera's place (datasets of map_set.py). The cabin camera is covered in
    # an eighth of the samples: with the pictures always good, a model has no reason to read the map (v5_strip, 2026-12-24).
    _excavator("pi05_excavator_map192", dataclasses.replace(
        RTC, image_token_rows=(2, 14), dark_share=0.1, map_image=CAMERAS[0], camera_hidden=0.125, map_hidden=0.05)),
]


def check_prompt_length(cfg: _config.TrainConfig, tasks: list[str]) -> int:
    """Tokens of the longest prompt any joint angles can give; exits if training would cut it."""
    from openpi.models.tokenizer import PaligemmaTokenizer

    tokenizer, dims = PaligemmaTokenizer(1024), len(ExcavatorDataConfig.state_names)
    states = [np.full(dims, x) for x in (-2.0, 0.99)]  # bin -1 (below q01) and three-digit bins
    longest = max(int(tokenizer.tokenize(task, state)[1].sum()) for task in tasks for state in states)
    if longest > cfg.model.max_token_len:
        raise SystemExit(f"prompts need {longest} tokens but are padded to {cfg.model.max_token_len} (PROMPT_TOKENS)")
    return longest


def register() -> None:
    for cfg in CONFIGS:
        if cfg.name not in _config._CONFIGS_DICT:
            _config._CONFIGS.append(cfg)
            _config._CONFIGS_DICT[cfg.name] = cfg
