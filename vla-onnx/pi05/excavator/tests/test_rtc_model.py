"""CPU tests for training-time RTC on OpenPI pi0.5 (dummy-size Gemma, random weights).

    cd vla-onnx/pi05 && JAX_PLATFORMS=cpu third_party/openpi/.venv/bin/python -m pytest excavator/tests -q
"""
import pathlib
import sys

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import rtc_model  # noqa: E402

from openpi.models import pi0_config  # noqa: E402

# True fp32 matmuls: the GPU default (TF32) puts run-to-run kernel choice above the 2e-5 checks.
jax.config.update("jax_default_matmul_precision", "highest")

H = 10


def small(cls=rtc_model.Pi0RTCConfig, **kw):
    base = dict(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy", action_horizon=H,
                dtype="float32", max_token_len=16)
    if cls is rtc_model.Pi0RTCConfig:
        base["rtc_max_delay"] = kw.pop("rtc_max_delay", 4)
    return cls(**base, **kw)


@pytest.fixture(scope="module")
def model():
    """Random weights everywhere. At init OpenPI zeroes the AdaRMS modulation, so the gates
    are 0 and action tokens never mix; that would hide what these tests check."""
    graph, state = nnx.split(small().create(jax.random.key(0)))
    leaves, tree = jax.tree.flatten(state)
    keys = jax.random.split(jax.random.key(1), len(leaves))
    leaves = [x + 0.05 * jax.random.normal(k, x.shape, x.dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x
              for x, k in zip(leaves, keys)]
    return nnx.merge(graph, jax.tree.unflatten(tree, leaves))


def test_rmsnorm_2d_cond_is_stock_bit_exact():
    assert rtc_model.STOCK_RMSNORM is not None
    x = jax.random.normal(jax.random.key(1), (2, 5, 64))
    cond = jax.random.normal(jax.random.key(2), (2, 64))
    stock, row = rtc_model.STOCK_RMSNORM(), rtc_model.RowRMSNorm()
    params = stock.init(jax.random.key(3), x, cond)
    params = jax.tree.map(lambda p: p + 0.1 * jax.random.normal(jax.random.key(4), p.shape), params)
    a, ga = stock.apply(params, x, cond)
    b, gb = row.apply(params, x, cond)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ga, gb)
    # Same cond on every token through the per-token path.
    c, gc = row.apply(params, x, jnp.broadcast_to(cond[:, None], (2, 5, 64)))
    np.testing.assert_allclose(a, c, rtol=0, atol=1e-6)
    np.testing.assert_allclose(np.broadcast_to(ga, gc.shape), gc, rtol=0, atol=1e-6)


def test_same_parameters_as_stock_pi05():
    """A plain pi0.5 checkpoint loads into the RTC model unchanged."""
    shapes = lambda cfg: jax.tree.map(  # noqa: E731
        lambda a: (a.shape, a.dtype), nnx.state(nnx.eval_shape(cfg.create, jax.random.key(0))).to_pure_dict())
    assert shapes(small()) == shapes(small(pi0_config.Pi0Config))


def test_zero_delay_sampler_matches_stock(model):
    obs = small().fake_obs(2)
    noise = jax.random.normal(jax.random.key(5), (2, H, 32))
    stock = model.sample_actions(None, obs, num_steps=5, noise=noise)
    row = model.sample_actions(None, obs, num_steps=5, noise=noise,
                               action_prefix=jnp.zeros_like(noise), delay=jnp.zeros(2, jnp.int32))
    np.testing.assert_allclose(stock, row, rtol=0, atol=2e-5)


def test_prefix_rows_are_returned_exactly(model):
    obs = small().fake_obs(2)
    noise = jax.random.normal(jax.random.key(6), (2, H, 32))
    prefix = jax.random.normal(jax.random.key(7), (2, H, 32))
    delay = jnp.array([3, 0], jnp.int32)
    out = np.asarray(model.sample_actions(None, obs, num_steps=5, noise=noise, action_prefix=prefix, delay=delay))
    np.testing.assert_array_equal(out[0, :3], np.asarray(prefix)[0, :3])
    assert not np.allclose(out[0, 3:], np.asarray(prefix)[0, 3:])
    free = np.asarray(model.sample_actions(None, obs, num_steps=5, noise=noise))
    np.testing.assert_allclose(out[1], free[1], rtol=0, atol=2e-5)


def test_prefix_changes_the_free_rows(model):
    """The prefix is visible to the free rows through attention (what training teaches)."""
    obs = small().fake_obs(1)
    noise = jax.random.normal(jax.random.key(8), (1, H, 32))
    a = model.sample_actions(None, obs, num_steps=5, noise=noise, action_prefix=jnp.zeros((1, H, 32)), delay=3)
    b = model.sample_actions(None, obs, num_steps=5, noise=noise, action_prefix=jnp.ones((1, H, 32)), delay=3)
    assert float(jnp.max(jnp.abs(a[:, 3:] - b[:, 3:]))) > 1e-6


def test_loss_covers_postfix_rows_only(model):
    cfg = small()
    obs, act = cfg.fake_obs(8), jax.random.normal(jax.random.key(9), (8, H, 32))
    rng = jax.random.key(10)
    loss = np.asarray(model.compute_loss(rng, obs, act, train=False))
    delay = np.asarray(rtc_model.sample_delay(jax.random.split(rng, 4)[3], 8, cfg.rtc_max_delay, "uniform"))
    for b in range(8):
        assert np.all(loss[b, :delay[b]] == 0)
        assert np.all(loss[b, delay[b]:] > 0)
    kept = (np.arange(H)[None] >= delay[:, None]).sum()
    # train.py's jnp.mean equals the mean over kept rows: un-scale and compare.
    raw = loss * kept / loss.size
    np.testing.assert_allclose(loss.mean(), raw.sum() / kept, rtol=1e-6)


def test_delay_distributions():
    rng = jax.random.key(11)
    u = np.asarray(rtc_model.sample_delay(rng, 20000, 4, "uniform"))
    e = np.asarray(rtc_model.sample_delay(rng, 20000, 4, "exp"))
    assert u.min() == 0 and u.max() == 4 and abs(np.mean(u == 4) - 0.2) < 0.02
    assert e.min() == 0 and e.max() <= 4 and np.mean(e == 0) > 0.6
    assert np.all(np.asarray(rtc_model.sample_delay(rng, 5, 0, "uniform")) == 0)


THIRD_MASKED = {"base_0_rgb": True, "left_wrist_0_rgb": True, "right_wrist_0_rgb": False}


def batch_like_ours(b=2, tokens=16, filled=9):
    """Random pictures, the third camera masked, a prompt of `filled` tokens padded to `tokens`."""
    obs = small().fake_obs(b)
    keys = jax.random.split(jax.random.key(20), 4)
    images = {k: jax.random.uniform(r, (b, 224, 224, 3), minval=-1, maxval=1) for k, r in zip(THIRD_MASKED, keys)}
    prompt = jnp.zeros((b, tokens), jnp.int32).at[:, :filled].set(jax.random.randint(keys[3], (b, filled), 1, 200))
    return obs.replace(
        images=images, image_masks={k: jnp.full((b,), v) for k, v in THIRD_MASKED.items()}, tokenized_prompt=prompt,
        tokenized_prompt_mask=jnp.broadcast_to(jnp.arange(tokens) < filled, (b, tokens))
    ), jax.random.normal(jax.random.key(21), (b, H, 32))


def with_settings(model, **settings):
    """The same weights in a model built with other speed settings."""
    return nnx.merge(nnx.graphdef(small(**settings).create(jax.random.key(0))), nnx.state(model))


@pytest.mark.parametrize("settings", [
    {"used_images": ("base_0_rgb", "left_wrist_0_rgb")},
    {"vision_remat": "dots_saveable", "language_remat": "dots_with_no_batch_dims_saveable"},
    {"language_remat": "off"},
])
def test_speed_settings_change_neither_loss_nor_gradients(model, settings):
    obs, act = batch_like_ours()
    grad = nnx.value_and_grad(lambda m, o: jnp.mean(m.compute_loss(jax.random.key(22), o, act, train=True)))
    loss, g = grad(model, obs)
    fast_loss, fast_g = grad(with_settings(model, **settings), obs)
    np.testing.assert_allclose(loss, fast_loss, rtol=1e-5)
    for a, b in zip(jax.tree.leaves(g), jax.tree.leaves(fast_g), strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-4 * max(1e-3, float(jnp.abs(a).max())))


def test_prompt_padding_length_does_not_matter(model):
    short, act = batch_like_ours(tokens=12)
    long, _ = batch_like_ours(tokens=40)
    np.testing.assert_array_equal(short.tokenized_prompt[:, :9], long.tokenized_prompt[:, :9])
    a, b = (model.compute_loss(jax.random.key(23), o, act, train=False) for o in (short, long))
    np.testing.assert_allclose(a, b, rtol=1e-5)


def test_image_token_rows(model):
    obs, act = batch_like_ours()
    # The kept tokens are the stock ones, bit for bit: rows 2-13 of each picture, then the prompt.
    two = {"used_images": ("base_0_rgb", "left_wrist_0_rgb")}
    full = with_settings(model, **two).embed_prefix(obs)
    bars = with_settings(model, image_token_rows=(2, 14), **two)
    short = bars.embed_prefix(obs)
    assert short[0].shape[1] == 2 * 192 + 16
    for a, b in zip(full, short, strict=True):
        a, b = (np.moveaxis(np.asarray(x), -1 if x.ndim == 1 else 1, 0) for x in (a, b))
        np.testing.assert_array_equal(np.concatenate([a[32:224], a[288:480], a[512:]]), b)
    out = bars.sample_actions(None, obs, num_steps=2, noise=act, action_prefix=act, delay=3)
    assert out.shape == act.shape and np.isfinite(out).all()


def test_black_bars_are_required():
    import config

    check = config.RequireBlackBars((2, 14))
    good = np.zeros((224, 224, 3), np.uint8)
    good[28:196] = 200
    data = {"image": {"base_0_rgb": good, "left_wrist_0_rgb": good}}
    assert check(data) is data
    for row in (0, 27, 196, 223):
        bad = good.copy()
        bad[row, 5] = 1
        with pytest.raises(ValueError):
            check({"image": {"base_0_rgb": good, "left_wrist_0_rgb": bad}})


def test_config_guards():
    with pytest.raises(ValueError):
        small(image_token_rows=(14, 2))
    with pytest.raises(ValueError):
        small(used_images=("cam1",))
    with pytest.raises(ValueError):
        small(rtc_max_delay=H)
    with pytest.raises(ValueError):
        rtc_model.Pi0RTCConfig(pi05=False)


def test_darken():
    shape = (400, 8, 8, 3)
    images = {"a": jnp.full(shape, 0.2).at[:, 0].set(-1.0), "b": jnp.full(shape, -0.4)}
    out = rtc_model.darken(jax.random.key(30), images, 0.25)
    level = {k: np.asarray((out[k][:, 1:] + 1).mean((1, 2, 3)) / (images[k][:, 1:] + 1).mean((1, 2, 3))) for k in out}
    dark = level["a"] < 0.99
    assert 0.18 < dark.mean() < 0.32
    np.testing.assert_array_equal(out["a"][~dark], images["a"][~dark])  # the others are untouched
    assert level["a"][dark].min() > 0.09 and level["a"][dark].max() < 0.72 and np.median(level["a"][dark]) < 0.4
    np.testing.assert_allclose(level["a"][dark], level["b"][dark], atol=0.05)  # one room, one light
    np.testing.assert_array_equal(out["a"][:, 0], -1.0)  # black bars
    np.testing.assert_array_equal(out["a"][..., 0], out["a"][..., 2])  # grey stays grey


def test_dark_share_only_in_training(model):
    obs, act = batch_like_ours()
    night = with_settings(model, dark_share=1.0)
    loss = [[m.compute_loss(jax.random.key(31), obs, act, train=t) for t in (False, True)] for m in (model, night)]
    np.testing.assert_array_equal(loss[0][0], loss[1][0])
    assert not np.array_equal(loss[0][1], loss[1][1])


def test_change_map():
    grey = np.zeros((300, 224, 224), np.float32)
    grey[:, 28:196] = 128
    grey[:, 28:98, :112] = 2  # a video's ringing around unknown cells
    image = jnp.repeat(jnp.asarray(grey)[..., None] / 127.5 - 1, 3, axis=-1)
    out = np.asarray((rtc_model.change_map(jax.random.key(40), image) + 1) * 127.5)
    assert np.abs(out[:, 28:98, :112]).max() < 1e-3 and np.abs(out[:, :28]).max() < 1e-3  # unknown and bars stay 0
    known = out[:, 98:196, :, 0].reshape(300, -1)
    level = known.max(1)
    assert np.allclose(np.where(known > 0, known, level[:, None]), level[:, None], atol=1e-2)  # one shift for all cells
    assert 3.5 < level.std() < 6 and abs(level.mean() - 128) < 1.5
    assert 0.03 < (known == 0).mean() < 0.07 and (known == 0).mean(1).max() < 0.12
    np.testing.assert_array_equal(out[..., 0], out[..., 2])


def test_hide():
    images = {"cam": jnp.full((800, 32, 32, 3), 0.3).at[:, :4].set(-1.0), "map": jnp.full((800, 32, 32, 3), 0.5)}
    out = {k: np.asarray(v) for k, v in rtc_model.hide(jax.random.key(41), images, "cam", 0.25, "map", 0.1).items()}
    share = (out["cam"][:, 4:, :, 0] != np.float32(0.3)).mean((1, 2))
    assert 0.09 < (share > 0.999).mean() < 0.2 and (share > 0).mean() < 0.3 and ((share > 0) & (share < 0.999)).any()
    gone = (out["map"] == -1).all((1, 2, 3))
    assert 0.06 < gone.mean() < 0.14 and (out["map"][~gone] == 0.5).all()
    assert not (gone & (share > 0)).any()  # never both
    np.testing.assert_array_equal(out["cam"][:, :4], -1.0)


def test_map_only_changed_in_training(model):
    obs, act = batch_like_ours()
    names = tuple(rtc_model._model.IMAGE_KEYS[:2])
    plain = with_settings(model, used_images=names)
    mapped = with_settings(model, used_images=names, map_image=names[0], camera_hidden=0.5, map_hidden=0.5)
    loss = [[m.compute_loss(jax.random.key(42), obs, act, train=t) for t in (False, True)] for m in (plain, mapped)]
    np.testing.assert_array_equal(loss[0][0], loss[1][0])
    assert not np.array_equal(loss[0][1], loss[1][1])


def test_hide_joints():
    from openpi.models.tokenizer import PaligemmaTokenizer

    tokenizer, b = PaligemmaTokenizer(48), 400
    angles = [np.array(a) for a in ([-2.0, 0.99, 0.5], [0.0, 0.0, 0.0])]
    tokens, mask = (np.stack(x) for x in zip(*(tokenizer.tokenize("scoop the sand and dump it into the container", a)
                                               for a in angles * (b // 2))))
    delay = jnp.full(b, 7)
    kept, new_delay = rtc_model.hide_joints(jax.random.key(0), jnp.asarray(tokens), jnp.asarray(mask), delay, 0.25)
    kept, new_delay = np.asarray(kept), np.asarray(new_delay)
    changed = (kept != mask).any(1)
    assert 0.18 < changed.mean() < 0.32
    assert set(new_delay) == {0, 7} and (new_delay[~changed] == 7).all() and 0.3 < (new_delay[changed] == 0).mean() < 0.7
    for i in np.flatnonzero(changed)[:20]:  # what is left reads as if no angles had been given, whichever they were
        text = tokenizer._tokenizer.decode([int(x) for x in tokens[i][kept[i]]])
        assert text.strip() == "Task: scoop the sand and dump it into the container, State:;\nAction:"


def test_hidden_joints_do_not_reach_the_plan(model):
    obs, act = batch_like_ours()
    prompt = obs.tokenized_prompt.at[:, 2].set(rtc_model.STATE_WORD).at[:, 7].set(rtc_model.STATE_END)
    here, there = (obs.replace(tokenized_prompt=prompt.at[:, 4:7].set(jnp.array(x))) for x in ([5, 6, 7], [8, 9, 10]))
    blind = with_settings(model, joints_hidden=1.0)
    loss = lambda m, o, t: np.asarray(m.compute_loss(jax.random.key(51), o, act, train=t))
    np.testing.assert_array_equal(loss(blind, here, True), loss(blind, there, True))
    assert not np.array_equal(loss(model, here, True), loss(model, there, True))
    np.testing.assert_array_equal(loss(blind, here, False), loss(model, here, False))
