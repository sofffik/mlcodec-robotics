"""The faster pass through SmolVLA gives the same loss and gradients, and training on stored features the same as on pictures. Small random model; its
configuration comes from the Hub."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot.policies.smolvla.modeling_smolvla")
pytest.importorskip("transformers")
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from mlcodec_robotics import frozen


def make(dtype=torch.float32, **kw):
    torch.manual_seed(0)
    F = lambda t, *s: PolicyFeature(type=t, shape=s)
    c = SmolVLAConfig(
        input_features={
            "observation.state": F(FeatureType.STATE, 6),
            "observation.images.a": F(FeatureType.VISUAL, 3, 60, 80),
            "observation.images.b": F(FeatureType.VISUAL, 3, 60, 80),
        },
        output_features={"action": F(FeatureType.ACTION, 6)},
        device="cpu",
        load_vlm_weights=False,
        chunk_size=8,
        n_action_steps=8,
        resize_imgs_with_padding=(128, 128),
        **{"num_vlm_layers": 4, **kw},
    )
    p = SmolVLAPolicy(c)
    v = p.model.vlm_with_expert.get_vlm_model().vision_model
    v.encoder.layers = v.encoder.layers[:1]
    return p.to(dtype).train()


def batch(p, n=3):
    g = torch.Generator().manual_seed(1)
    m = torch.ones(n, 9, dtype=torch.bool)
    m[1, 5:] = False
    return {
        "observation.state": torch.randn(n, 6, generator=g),
        "action": torch.randn(n, 8, 6, generator=g),
        "observation.language.tokens": torch.randint(5, 40000, (n, 9), generator=g),
        "observation.language.attention_mask": m,
        "observation.images.a": torch.rand(n, 3, 60, 80, generator=g),
        "observation.images.b": torch.rand(n, 3, 60, 80, generator=g),
    }


def run(p, b):
    p.zero_grad(set_to_none=True)
    torch.manual_seed(5)
    l, _ = p.forward(dict(b))
    l.backward()
    return l.item(), {n: q.grad.clone() for n, q in p.named_parameters() if q.grad is not None}


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"attention_mode": "self_attn"},
        {"num_expert_layers": 2, "self_attn_every_n_layers": -1},
        {"self_attn_every_n_layers": 3},
        {"add_image_special_tokens": True},
        {"prefix_length": 90},
        {"train_state_proj": False},
    ],
)
def test_same_loss_and_gradients(kw):
    p = make(**kw)
    b = batch(p)
    l, g = run(p, b)
    names = [n for n, _ in p.named_parameters()]
    calls = []
    frozen.speed_up(p)
    keep = frozen._prefix
    frozen._prefix = lambda *a: calls.append(1) or keep(*a)
    try:
        l2, g2 = run(p, b)
    finally:
        frozen._prefix = keep
    assert bool(calls) == ("prefix_length" not in kw)  # a padded prefix goes the original way
    assert set(g) == set(g2) and names == [n for n, _ in p.named_parameters()] and abs(l - l2) < 1e-6 * abs(l)
    for n in g:
        assert (g[n] - g2[n]).norm() <= 1e-4 * g[n].norm() + 1e-9, n


def test_empty_text_places_are_left_out():
    """the published recipe fills the text up to 48 tokens: the places that are empty in the whole batch cost nothing and change nothing"""
    p = make()
    b = batch(p)
    fill = lambda x, v: torch.cat([x, torch.full((3, 7), v)], 1)
    b["observation.language.tokens"] = fill(b["observation.language.tokens"], 2)
    b["observation.language.attention_mask"] = fill(b["observation.language.attention_mask"], False)
    l, g = run(p, b)
    frozen.speed_up(p)
    seen = []
    keep = frozen._prefix
    frozen._prefix = lambda w, h, *a: seen.append(h.shape[1]) or keep(w, h, *a)
    try:
        l2, g2 = run(p, b)
        one = {k: v[:1] for k, v in b.items()}  # no sample with a shorter text: no mask is needed at all
        run(p, one)
    finally:
        frozen._prefix = keep
    T, _ = frozen._shape(p)
    assert seen == [2 * T + 9, 2 * T + 9]
    assert set(g) == set(g2) and abs(l - l2) < 1e-6 * abs(l)
    for n in g:
        assert (g[n] - g2[n]).norm() <= 1e-4 * g[n].norm() + 1e-9, n


def test_checks_itself_once_and_steps_back(monkeypatch):
    """if a new LeRobot computed something else, training would go on with LeRobot's own pass and a warning"""
    p = make()
    b = batch(p)
    l, g = run(p, b)
    frozen.speed_up(p)
    run(p, b)
    w = p.model.vlm_with_expert
    assert w.mrob_checked and w.forward != w.mrob_whole
    q = make()
    frozen.speed_up(q)
    good = frozen._trained
    monkeypatch.setattr(frozen, "_trained", lambda *a: 1.2 * good(*a))
    with pytest.warns(UserWarning, match="LeRobot's own"):
        l2, g2 = run(q, b)
    assert l2 == l and all(torch.equal(g[n], g2[n]) for n in g)
    monkeypatch.undo()
    assert run(q, b)[0] == l and q.model.vlm_with_expert.forward == q.model.vlm_with_expert.mrob_whole


def test_rounding_in_bfloat16_passes_the_check(monkeypatch):
    p = make(torch.bfloat16)
    p.model.vlm_with_expert.lm_expert.float()
    for m in (
        p.model.state_proj,
        p.model.action_in_proj,
        p.model.action_out_proj,
        p.model.action_time_mlp_in,
        p.model.action_time_mlp_out,
    ):
        m.float()
    frozen.speed_up(p)
    monkeypatch.setattr(frozen, "TOLERANCE", 0.02)  # well inside the tolerance in use
    run(p, batch(p))
    assert p.model.vlm_with_expert.forward != p.model.vlm_with_expert.mrob_whole


def test_other_ways_through_the_model_stay():
    p = make()
    b = batch(p)
    torch.manual_seed(5)
    with torch.no_grad():
        a = p.model.sample_actions(
            *p.prepare_images(b),
            b["observation.language.tokens"],
            b["observation.language.attention_mask"],
            p.prepare_state(b),
            noise=torch.zeros(3, 8, 32),
        )
    frozen.speed_up(p)
    frozen.speed_up(p)
    with torch.no_grad():
        c = p.model.sample_actions(
            *p.prepare_images(b),
            b["observation.language.tokens"],
            b["observation.language.attention_mask"],
            p.prepare_state(b),
            noise=torch.zeros(3, 8, 32),
        )
    assert torch.equal(a, c)
    q = make(train_expert_only=False)
    f = q.model.vlm_with_expert.forward
    assert frozen.speed_up(q) is q and q.model.vlm_with_expert.forward == f
    for x in p.model.vlm_with_expert.vlm.parameters():
        x.requires_grad = True  # thawed later: the original pass, all gradients
    _, g = run(p, b)
    assert any(".vlm." in n and "text_model.layers" in n for n in g)


def test_features_instead_of_pictures():
    p = make(torch.bfloat16)
    b = batch(p)
    b = {k: v for k, v in b.items()}
    w = p.model.vlm_with_expert
    for m in (
        p.model.state_proj,
        p.model.action_in_proj,
        p.model.action_out_proj,
        p.model.action_time_mlp_in,
        p.model.action_time_mlp_out,
        w.lm_expert,
    ):
        m.float()
    l, g = run(p, b)
    frozen.speed_up(p)
    T, d = frozen._shape(p)
    with torch.no_grad():
        f = {
            k: w.embed_image(frozen._ready(b[k], (128, 128))).unsqueeze(1)
            for k in ("observation.images.a", "observation.images.b")
        }
    assert all(x.shape == (3, 1, T, d) and x.dtype == torch.bfloat16 for x in f.values())
    l1, g1 = run(p, b)
    l2, g2 = run(p, {**b, **f})
    assert l1 == l2 and all(torch.equal(g1[n], g2[n]) for n in g1)
    assert abs(l - l1) < 2e-2 * abs(l)  # bfloat16 rounds; the pictures and the features take the same way


def test_features_are_refused_when_the_vision_model_is_trained():
    p = frozen.speed_up(make(torch.bfloat16))
    T, d = frozen._shape(p)
    b = batch(p)
    b |= {k: torch.zeros(3, 1, T, d, dtype=torch.bfloat16) for k in b if "images" in k}
    next(p.model.vlm_with_expert.get_vlm_model().vision_model.parameters()).requires_grad = True  # as LoRA on it would
    with pytest.raises(ValueError, match="being trained"):
        p.forward(b)
    q = make()
    q.config.compile_model = True
    assert frozen.speed_up(q) is q and not hasattr(q.model.vlm_with_expert, "mrob_whole")


def test_fingerprint_sees_other_weights():
    p = make()
    a = frozen.fingerprint(p)
    assert a == frozen.fingerprint(p)
    q = next(p.model.vlm_with_expert.get_vlm_model().connector.parameters())
    q.data[0, 0] += 1
    assert a != frozen.fingerprint(p)


def test_packed_folder_serves_the_features(tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from mlcodec_robotics import storage  # noqa: F401
    from mlcodec_robotics.dataset import pack, unpack

    r = np.random.default_rng(0)
    keys = ["observation.images.a", "observation.images.b"]
    S = lambda n: {"dtype": "float32", "shape": (n,), "names": None}
    d = LeRobotDataset.create(
        "a/b",
        fps=10,
        root=tmp_path / "d",
        use_videos=False,
        features={
            "observation.state": S(6),
            "action": S(6),
            **{k: {"dtype": "image", "shape": (60, 80, 3), "names": ["height", "width", "channels"]} for k in keys},
        },
    )
    for e in range(3):
        for _ in range(5 + e):
            d.add_frame(
                {
                    "observation.state": r.normal(size=6).astype(np.float32),
                    "action": r.normal(size=6).astype(np.float32),
                    "task": "do",
                    **{k: r.integers(0, 256, (60, 80, 3), dtype=np.uint8) for k in keys},
                }
            )
        d.save_episode()
    d.finalize()
    pack(tmp_path / "d", tmp_path / "p")
    p = make(torch.bfloat16)
    info = frozen.write_features(tmp_path / "p", p, batch_size=4, device="cpu", num_workers=0)
    assert info["rows"] == 18
    f = frozen.Features(tmp_path / "p")
    assert f.verify()
    w = p.model.vlm_with_expert
    plain = LeRobotDataset("a/b", root=tmp_path / "p")
    assert plain[3][keys[0]].shape == (3, 60, 80)  # without `train`: pictures
    with torch.no_grad():
        want = w.embed_image(frozen._ready(torch.stack([plain[i][keys[1]] for i in range(4)]), (128, 128)))
    assert torch.equal(f.rows(keys[1], range(4)), want)
    frozen.wanted = True
    try:
        for delta in (None, {"action": [0, 0.1, 0.2], **{k: [0] for k in keys}}, {k: [-0.1, 0] for k in keys}):
            x = LeRobotDataset("a/b", root=tmp_path / "p", delta_timestamps=delta)
            y = x[7]
            steps = (len(delta[keys[0]]),) if delta else ()
            assert y[keys[0]].shape == (*steps, 1, *f.shape[1:]) and torch.equal(
                y[keys[0]].reshape(-1, *f.shape[1:])[-1], f.rows(keys[0], [7])[0]
            )
            b = next(iter(torch.utils.data.DataLoader(x, 5)))
            assert len(b[keys[1]]) == 5
        frozen.speed_up(p)
        assert frozen.served
        q = make(torch.bfloat16)
        next(q.model.vlm_with_expert.get_vlm_model().connector.parameters()).data[0, 0] += 1
        with pytest.raises(ValueError, match="another vision model"):
            frozen.speed_up(q)
        x.reader.pictures_again()
        assert x[7][keys[0]].shape[-3:] == (3, 60, 80)
        assert LeRobotDataset("a/b", root=tmp_path / "p", image_transforms=lambda z: z)[7][keys[0]].shape == (3, 60, 80)
    finally:
        frozen.wanted = False
        frozen.served.clear()
    unpack(tmp_path / "p", tmp_path / "u")
    assert LeRobotDataset("a/b", root=tmp_path / "u")[7]["observation.state"].equal(plain[7]["observation.state"])
