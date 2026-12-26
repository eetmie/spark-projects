"""Training-time RTC for OpenPI pi0.5 (Mode C of kaivuriprokkis RTC_PLAN.md).

Black, Ren, Equi, Levine, "Training-Time Action Conditioning for Efficient Real-Time
Chunking", arXiv 2512.05964, Algorithm 1. Per sample a delay d is drawn; action rows < d
are the clean ground truth with their own flow time set to "clean", and the loss covers
only rows >= d. At inference the committed rows of the previous chunk are written into
rows < d before every step. No extra forward pass and no new parameters.

OpenPI's time runs noise 1 -> actions 0, so "clean" is t = 0 here (the paper's 1.0).

What changes in pi0.5: the action expert's AdaRMS takes one time vector per sample
([B, emb], `modulation[:, None, :]` in gemma.RMSNorm). Per-row time needs [B, H, emb].
`RowRMSNorm` replaces gemma.RMSNorm: identical math and parameter names, and a 2-D cond
takes the original path, so plain configs and checkpoints are unaffected. The exporter's
`--row-time` templates and `conditioning_clean_fp16.npy` are the inference side of this.

Delay d is drawn from {0..rtc_max_delay} (inclusive), uniform or with exponentially
decreasing weights (the paper's simulation setting).

Three settings only make training faster; parameters and loss stay those of the stock computation
(tests/test_rtc_model.py):
- `used_images`: OpenPI always encodes three pictures and carries 3 x 256 tokens, although the third
  camera of the excavator is a masked zero picture. Masked tokens are neither attended to nor counted
  in the positions, so leaving that camera out changes nothing. It must be masked in every sample
  (config.ExcavatorInputs).
- `vision_remat`, `language_remat`: which intermediate results stay in memory for the backward pass
  instead of being computed again. Names from jax.checkpoint_policies ("nothing_saveable" is
  OpenPI's), or for the language model "off" to keep everything.

One more does change what the model computes, so it must be the same in training, export and runtime:
- `image_token_rows` (first, end): keep only these rows of the 16x16 patch grid. A 4:3 picture fills
  168 of 224 pixel rows, so patch rows 0, 1, 14 and 15 are black bars, 128 of 512 image tokens. The
  vision network still encodes all 256 patches; the bars' tokens are left out of the language model's
  prefix. (Leaving them out before the vision network was 7 % worse on held-out takes after 120 steps.)
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
from typing import Literal

import einops
import flax.linen as nn
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from typing_extensions import override

from openpi.models import gemma as _gemma
from openpi.models import model as _model
from openpi.models import pi0 as _pi0
from openpi.models import pi0_config
from openpi.models import siglip as _siglip
from openpi.shared import array_typing as at

CLEAN_TIME = 0.0  # OpenPI convention: t = 1 noise, t = 0 actions


class RowRMSNorm(nn.Module):
    """gemma.RMSNorm that also accepts a per-token cond [B, T, D]. Same parameters."""

    @nn.compact
    def __call__(self, x, cond):
        dtype = x.dtype
        var = jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True)
        normed_inputs = jnp.asarray(x * jnp.reciprocal(jnp.sqrt(var + 1e-06)))
        if cond is None:
            scale = self.param("scale", nn.initializers.zeros_init(), (x.shape[-1]))
            normed_inputs = normed_inputs * (1 + scale)
            return normed_inputs.astype(dtype), None
        modulation = nn.Dense(x.shape[-1] * 3, kernel_init=nn.initializers.zeros, dtype=dtype)(cond)
        if modulation.ndim == 2:
            modulation = modulation[:, None, :]
        elif modulation.shape[:2] != x.shape[:2]:
            raise ValueError(f"per-token cond {cond.shape} does not match tokens {x.shape}")
        scale, shift, gate = jnp.split(modulation, 3, axis=-1)
        normed_inputs = normed_inputs * (1 + scale) + shift
        return normed_inputs.astype(dtype), gate


STOCK_RMSNORM = _gemma.RMSNorm if _gemma.RMSNorm.__name__ == "RMSNorm" else None


def install_row_rmsnorm() -> None:
    """Swap gemma.RMSNorm for RowRMSNorm. Block/Module look it up by global name at call or
    setup time, so this must run before a model is created; Pi0RTCConfig.create does it."""
    _gemma.RMSNorm = RowRMSNorm


class RematModule(_gemma.Module):
    """gemma.Module with a choice of what the backward pass recomputes. Same parameters."""

    remat_policy: str = "nothing_saveable"

    def setup(self):
        block = _gemma.Block
        if self.remat_policy != "off":
            block = nn.remat(block, prevent_cse=False, static_argnums=(5,),
                             policy=getattr(jax.checkpoint_policies, self.remat_policy))
        self.embedder = _gemma.Embedder(
            vocab_size=_gemma.PALIGEMMA_VOCAB_SIZE, embed_dim=self.configs[0].width, name="embedder"
        )
        self.layers = nn.scan(
            block,
            variable_axes={"params": 0},
            split_rngs={"params": True, "dropout": True},
            in_axes=(0, nn.broadcast, nn.broadcast, nn.broadcast, nn.broadcast),
            length=self.configs[0].depth,
        )(configs=self.configs, dropout=self.dropout, dropout_bdims=self.dropout_bdims)
        self.final_norms = [_gemma.RMSNorm(name=_gemma._name("final_norm", i)) for i in range(len(self.configs))]


@contextlib.contextmanager
def _networks(config: Pi0RTCConfig):
    """Pi0.__init__ builds its two networks from these module attributes, without our settings."""
    stock = _gemma.Module, _siglip.Module
    _gemma.Module = functools.partial(RematModule, remat_policy=config.language_remat)
    _siglip.Module = functools.partial(stock[1], remat_policy=config.vision_remat)
    try:
        yield
    finally:
        _gemma.Module, _siglip.Module = stock


def sample_delay(rng, batch: int, max_delay: int, dist: str) -> jax.Array:
    """[batch] int32 in {0..max_delay}."""
    if max_delay == 0:
        return jnp.zeros((batch,), jnp.int32)
    if dist == "uniform":
        return jax.random.randint(rng, (batch,), 0, max_delay + 1)
    if dist == "exp":
        # weights e^-d, normalized: higher delays get less supervision (paper, simulation).
        logits = -jnp.arange(max_delay + 1, dtype=jnp.float32)
        return jax.random.categorical(rng, logits, shape=(batch,)).astype(jnp.int32)
    raise ValueError(f"unknown delay distribution {dist!r}")


def prefix_mask(delay: jax.Array, horizon: int) -> jax.Array:
    """[B, H] bool, True on rows < delay."""
    return jnp.arange(horizon)[None, :] < delay[:, None]


DARK_GAIN, DARK_NOISE = (0.1, 0.7), 0.3


def darken(rng: jax.Array, images: dict[str, jax.Array], share: float) -> dict[str, jax.Array]:
    """A `share` of the samples as in a dark room: all cameras at 0.1 to 0.7 of their brightness, with the grain
    of a camera short of light (sigma up to 0.3 * sqrt(grey value)). OpenPI's ColorJitter only reaches 0.7. The
    pictures are in [-1, 1]; black bars stay black, the grain is the same in the three colour channels."""
    pick, level, strength, *grain = jax.random.split(rng, 3 + len(images))
    one = (next(iter(images.values())).shape[0], 1, 1, 1)
    dark = jax.random.bernoulli(pick, share, one)
    gain = jnp.exp(jax.random.uniform(level, one, minval=np.log(DARK_GAIN[0]), maxval=np.log(DARK_GAIN[1])))
    amount = jax.random.uniform(strength, one, maxval=DARK_NOISE)
    out = {}
    for key, (name, image) in zip(grain, images.items(), strict=True):
        grey = jnp.maximum(image + 1, 0) * 127.5 * gain
        grey = grey + jax.random.normal(key, (*image.shape[:3], 1)) * amount * jnp.sqrt(grey)
        out[name] = jnp.where(dark, jnp.clip(grey, 0, 255) / 127.5 - 1, image)
    return out


MAP_UNKNOWN = 8  # grey values under this mean "height not known": known ones are 16 to 240 (12 cm = 112)
MAP_SHIFT, MAP_HOLES, MAP_CELL = 4.7, 0.1, 3.5  # grey values (5 mm); largest share of cells lost; pixels per cell


def change_map(rng: jax.Array, image: jax.Array) -> jax.Array:
    """A height map as another moment of the real robot could give it: all heights shifted together (standard deviation
    5 mm) and up to a tenth of its cells unknown. `image` is the picture before OpenPI's own changes, in [-1, 1]:
    those turn it and alter its brightness, which is the height."""
    shift_rng, share_rng, hole_rng = jax.random.split(rng, 3)
    b, h, w = image.shape[:3]
    grey = (image[..., :1] + 1) * 127.5
    shift = MAP_SHIFT * jax.random.normal(shift_rng, (b, 1, 1, 1))
    lost = jax.random.uniform(share_rng, (b, 1, 1), maxval=MAP_HOLES)
    cells = jax.random.uniform(hole_rng, (b, int(h / MAP_CELL), int(w / MAP_CELL))) < lost
    rows, columns = ((np.arange(n) / MAP_CELL).astype(int) for n in (h, w))
    known = (grey >= MAP_UNKNOWN) & ~cells[:, rows][:, :, columns][..., None]
    grey = jnp.where(known, jnp.clip(grey + shift, 16, 240), 0.0)
    return jnp.repeat(grey / 127.5 - 1, 3, axis=-1)


def hide(rng: jax.Array, images: dict[str, jax.Array], camera: str, camera_share: float, map_name: str, map_share: float):
    """In `camera_share` of the samples something is in front of the camera (one grey, brighter to one side, over all of
    the picture or a part of it) and in `map_share` others the map is missing, so neither can be relied on alone."""
    pick, where, grey_rng, slope_rng = jax.random.split(rng, 4)
    image = images[camera]
    b, h, w = image.shape[:3]
    draw = jax.random.uniform(pick, (b, 1, 1, 1))
    low, high = jnp.sort(jax.random.uniform(where, (2, b, 2), minval=-0.5, maxval=1.5), axis=0)  # half reach over an edge
    y, x = jnp.arange(h)[None, :, None] / h, jnp.arange(w)[None, None, :] / w
    inside = (y >= low[:, 0, None, None]) & (y < high[:, 0, None, None]) & (x >= low[:, 1, None, None]) & (x < high[:, 1, None, None])
    covered = inside[..., None] | (draw < camera_share / 2)  # half of them: the whole picture
    slope = jax.random.uniform(slope_rng, (b, 2, 1, 1), minval=-60, maxval=60)
    cover = jax.random.uniform(grey_rng, (b, 1, 1), maxval=200) + slope[:, 0] * (y - 0.5) + slope[:, 1] * (x - 0.5)
    cover = jnp.clip(cover, 0, 255)[..., None] / 127.5 - 1
    bars = (image == -1).all(axis=(2, 3), keepdims=True)
    return {**images, camera: jnp.where((draw < camera_share) & covered & ~bars, cover, image),
            map_name: jnp.where(draw > 1 - map_share, -1.0, images[map_name])}


STATE_WORD, STATE_END = 3040, 235289  # tokens "State" and ";" of the prompt "..., State: 131 87 200;\nAction: "


def hide_joints(rng: jax.Array, tokens: jax.Array, mask: jax.Array, delay: jax.Array, share: float):
    """In `share` of the samples the prompt is masked where the joint angles stand, so the plan has to come from the
    pictures; half of these have no committed rows either, which show the running motion. Returns (mask, delay)."""
    draw = jax.random.uniform(rng, (tokens.shape[0], 1))
    place = jnp.arange(tokens.shape[1])[None]
    first = jnp.argmax(tokens == STATE_WORD, axis=1)[:, None] + 2  # after the word and its colon
    end = jnp.argmax(tokens == STATE_END, axis=1)[:, None]
    hidden = (draw < share) & (place >= first) & (place < end)
    return mask & ~hidden, jnp.where(draw[:, 0] < share / 2, 0, delay)


@dataclasses.dataclass(frozen=True)
class Pi0RTCConfig(pi0_config.Pi0Config):
    rtc_max_delay: int = 20  # rows; >= the runtime's largest committed prefix (latency x fps)
    rtc_delay_dist: Literal["uniform", "exp"] = "uniform"
    used_images: tuple[str, ...] | None = None  # None: all three, as stock
    vision_remat: str = "nothing_saveable"
    language_remat: str = "nothing_saveable"
    image_token_rows: tuple[int, int] | None = None  # None: all 16 rows of patches, as stock
    dark_share: float = 0.0  # share of the training samples shown as in a dark room, see darken()
    map_image: str | None = None  # this picture is a height map, not a camera: change_map() instead of OpenPI's changes
    camera_hidden: float = 0.0  # with map_image: share of the samples with the camera covered, see hide()
    map_hidden: float = 0.0  # with map_image: share of the samples without the map
    joints_hidden: float = 0.0  # share of the training samples without the joint angles, see hide_joints()

    def __post_init__(self):
        super().__post_init__()
        if self.image_token_rows is not None and not 0 <= self.image_token_rows[0] < self.image_token_rows[1] <= 16:
            raise ValueError(f"image_token_rows {self.image_token_rows}: (first, end) of 16 rows")
        if self.used_images is not None and not set(self.used_images) <= set(_model.IMAGE_KEYS):
            raise ValueError(f"used_images {self.used_images}: choose from {_model.IMAGE_KEYS}")
        if self.map_image is not None and (len(self.used_images or ()) != 2 or self.map_image not in self.used_images):
            raise ValueError(f"map_image {self.map_image}: needs used_images with it and one camera")
        if self.map_image is None and (self.camera_hidden or self.map_hidden):
            raise ValueError("camera_hidden and map_hidden need map_image")
        if not self.pi05:
            raise ValueError("training-time RTC is implemented for pi0.5 (AdaRMS time) only")
        if not 0 <= self.rtc_max_delay < self.action_horizon:
            raise ValueError("rtc_max_delay must be in [0, action_horizon)")

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0RTC":
        install_row_rmsnorm()
        with _networks(self):
            return Pi0RTC(self, rngs=nnx.Rngs(rng))


class Pi0RTC(_pi0.Pi0):
    def __init__(self, config: Pi0RTCConfig, rngs: nnx.Rngs):
        super().__init__(config, rngs)
        self.rtc_max_delay = config.rtc_max_delay
        self.rtc_delay_dist = config.rtc_delay_dist
        self.used_images = config.used_images
        self.image_token_rows = config.image_token_rows
        self.dark_share = config.dark_share
        self.map_image, self.camera_hidden, self.map_hidden = config.map_image, config.camera_hidden, config.map_hidden
        self.joints_hidden = config.joints_hidden

    def embed_prefix(self, obs):
        if self.used_images is not None:
            obs = obs.replace(
                images={k: obs.images[k] for k in self.used_images},
                image_masks={k: obs.image_masks[k] for k in self.used_images},
            )
        tokens, mask, ar_mask = super().embed_prefix(obs)
        if self.image_token_rows is not None:
            first, end = (16 * row for row in self.image_token_rows)
            images = 256 * len(obs.images)
            kept = [np.arange(v + first, v + end) for v in range(0, images, 256)]
            keep = np.concatenate([*kept, np.arange(images, tokens.shape[1])])
            tokens, mask, ar_mask = tokens[:, keep], mask[:, keep], ar_mask[keep]
        return tokens, mask, ar_mask

    def embed_suffix(self, obs, noisy_actions, timestep):
        """`timestep` [B] (stock) or [B, H] (per row). Per row returns adarms_cond [B, H, emb]."""
        if timestep.ndim == 1:
            return super().embed_suffix(obs, noisy_actions, timestep)
        b, h = timestep.shape
        action_tokens = self.action_in_proj(noisy_actions)
        time_emb = _pi0.posemb_sincos(
            timestep.reshape(-1), self.action_in_proj.out_features, min_period=4e-3, max_period=4.0
        )
        time_emb = nnx.swish(self.time_mlp_in(time_emb))
        time_emb = nnx.swish(self.time_mlp_out(time_emb))
        adarms_cond = time_emb.reshape(b, h, -1)
        input_mask = jnp.ones(action_tokens.shape[:2], dtype=jnp.bool_)
        ar_mask = jnp.array([True] + [False] * (self.action_horizon - 1))
        return action_tokens, input_mask, ar_mask, adarms_cond

    def _llm(self, *args, **kwargs):
        # The Module signature annotates adarms_cond as [b, d]; a per-row cond is [b, h, d].
        with at.disable_typechecking():
            return self.PaliGemma.llm(*args, **kwargs)

    @override
    def compute_loss(self, rng, observation, actions, *, train: bool = False):
        preprocess_rng, noise_rng, time_rng, delay_rng = jax.random.split(rng, 4)
        recorded = observation.images
        observation = _model.preprocess_observation(
            preprocess_rng, observation, train=train, image_keys=self.used_images or _model.IMAGE_KEYS
        )
        if train and self.dark_share:
            dark_rng = jax.random.fold_in(preprocess_rng, 1)
            observation = observation.replace(images=darken(dark_rng, observation.images, self.dark_share))
        if train and self.map_image:
            map_rng, hide_rng = (jax.random.fold_in(preprocess_rng, i) for i in (2, 3))
            images = {**observation.images, self.map_image: change_map(map_rng, recorded[self.map_image])}
            camera, = (k for k in images if k != self.map_image)
            images = hide(hide_rng, images, camera, self.camera_hidden, self.map_image, self.map_hidden)
            observation = observation.replace(images=images)

        b, h = actions.shape[0], actions.shape[1]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, (b,)) * 0.999 + 0.001
        delay = sample_delay(delay_rng, b, self.rtc_max_delay, self.rtc_delay_dist)
        if train and self.joints_hidden:
            prompt_mask, delay = hide_joints(jax.random.fold_in(preprocess_rng, 4), observation.tokenized_prompt,
                                             observation.tokenized_prompt_mask, delay, self.joints_hidden)
            observation = observation.replace(tokenized_prompt_mask=prompt_mask)
        prefix = prefix_mask(delay, h)
        row_time = jnp.where(prefix, CLEAN_TIME, time[:, None])  # [B, H]
        t = row_time[..., None]
        x_t = t * noise + (1 - t) * actions  # prefix rows are exactly the clean actions
        u_t = noise - actions

        prefix_tokens, prefix_mask_, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, row_time)
        input_mask = jnp.concatenate([prefix_mask_, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = _pi0.make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (_, suffix_out), _ = self._llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        # train.py takes jnp.mean of this [B, H] array. Scaling the masked rows by
        # count/kept turns that mean into the mean over kept (postfix) rows only.
        per_row = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        keep = jnp.logical_not(prefix).astype(per_row.dtype)
        return per_row * keep * (keep.size / jnp.maximum(jnp.sum(keep), 1.0))

    @override
    def sample_actions(
        self,
        rng,
        observation,
        *,
        num_steps: int = 10,
        noise=None,
        action_prefix=None,
        delay=None,
    ):
        """Stock sampler when `delay` is None. Otherwise rows < delay[b] are set to
        action_prefix [B, H, D] (normalized model space) before every step, fed clean time,
        and returned unchanged."""
        if delay is None:
            return super().sample_actions(rng, observation, num_steps=num_steps, noise=noise)
        observation = _model.preprocess_observation(None, observation, train=False)
        dt = -1.0 / num_steps
        b = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (b, self.action_horizon, self.action_dim))
        delay = jnp.broadcast_to(jnp.asarray(delay, jnp.int32), (b,))
        prefix = prefix_mask(delay, self.action_horizon)
        hold = prefix[..., None]

        prefix_tokens, pmask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = _pi0.make_attn_mask(pmask, prefix_ar_mask)
        positions = jnp.cumsum(pmask, axis=1) - 1
        _, kv_cache = self._llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            x_t, time = carry
            x_t = jnp.where(hold, action_prefix, x_t)
            row_time = jnp.where(prefix, CLEAN_TIME, time)
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, row_time)
            suffix_attn_mask = _pi0.make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn = einops.repeat(pmask, "b p -> b s p", s=suffix_tokens.shape[1])
            full_attn_mask = jnp.concatenate([prefix_attn, suffix_attn_mask], axis=-1)
            pos = jnp.sum(pmask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
            (_, suffix_out), _ = self._llm(
                [None, suffix_tokens], mask=full_attn_mask, positions=pos, kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
            return x_t + dt * v_t, time + dt

        def cond(carry):
            return carry[1] >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return jnp.where(hold, action_prefix, x_0)
