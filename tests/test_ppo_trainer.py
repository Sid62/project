"""Unit tests for GAE, PPO-Clip update on toy bandit, and BC agreement."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import get_thresholds
from src.rl.ppo_acds.bc import collect_bc_dataset, train_bc
from src.rl.ppo_acds.buffer import RolloutBatch, compute_gae
from src.rl.ppo_acds.features import OBS_DIM


def test_gae_matches_reference():
    rewards = [1.0, 2.0, -0.5]
    values = [0.5, 1.0, 0.2]
    dones = [False, False, True]
    gamma = 0.99
    lam = 0.95

    adv, ret = compute_gae(rewards, values, dones, gamma=gamma, gae_lambda=lam, last_value=0.0)

    # Hand-computed backward pass:
    d2 = -0.5 + 0.0 - 0.2  # -0.7
    a2 = d2
    d1 = 2.0 + gamma * 0.2 - 1.0
    a1 = d1 + gamma * lam * a2
    d0 = 1.0 + gamma * 1.0 - 0.5
    a0 = d0 + gamma * lam * a1

    expected_adv = np.array([a0, a1, a2], dtype=np.float32)
    expected_ret = expected_adv + np.array(values, dtype=np.float32)
    assert np.allclose(adv, expected_adv, atol=1e-5)
    assert np.allclose(ret, expected_ret, atol=1e-5)


def test_ppo_loss_toy_bandit():
    torch = pytest.importorskip("torch")
    from src.rl.ppo_acds.policy import RunningNorm, build_actor_critic
    from src.rl.ppo_acds.ppo import PPOHyperparams, ppo_update

    torch.manual_seed(0)
    model = build_actor_critic(obs_dim=OBS_DIM, hidden_dim=32, action_dim=2)
    norm = RunningNorm(dim=OBS_DIM)
    hp = PPOHyperparams(
        lr=1e-2,
        epochs=4,
        minibatch_size=64,
        kl_ref_coef=0.0,
        target_kl=0.2,
    )
    opt = torch.optim.Adam(model.parameters(), lr=hp.lr)
    gen = torch.Generator().manual_seed(123)
    rng = np.random.Generator(np.random.PCG64(123))

    # Contextual bandit: action 1 yields reward +1.0, action 0 yields reward -1.0
    fixed_obs = np.zeros(OBS_DIM, dtype=np.float32)
    fixed_obs[0] = 1.0

    for _ in range(30):
        episodes = []
        for _ep in range(32):
            obs_t = torch.from_numpy(norm.normalize(fixed_obs)).unsqueeze(0)
            act, lp, val, _ = model.act_stochastic(obs_t, gen)
            rew = 1.0 if act == 1 else -1.0
            episodes.append(
                [
                    {
                        "obs": fixed_obs.copy(),
                        "action": act,
                        "log_prob": lp,
                        "value": val,
                        "reward": rew,
                        "done": True,
                        "in_ppo_zone": True,
                    }
                ]
            )
        batch = RolloutBatch.from_episodes(episodes, gamma=hp.gamma, gae_lambda=hp.gae_lambda)
        ppo_update(
            model=model,
            ref_model=None,
            optimizer=opt,
            batch=batch,
            norm=norm,
            ref_norm=None,
            hp=hp,
            entropy_coef=0.01,
            rng=rng,
        )

    with torch.no_grad():
        obs_t = torch.from_numpy(norm.normalize(fixed_obs)).unsqueeze(0)
        logits, _ = model(obs_t)
        probs = torch.softmax(logits, dim=-1)
    assert float(probs[0, 1].item()) > 0.95


def test_bc_agreement_threshold():
    pytest.importorskip("torch")
    th = get_thresholds()
    dataset = collect_bc_dataset(seeds=[1001, 1002, 1003], thresholds=th, workers=1, max_steps=120)
    assert int(dataset["ppo_mask"].sum()) > 20
    _model, _norm, stats = train_bc(dataset, actor_epochs=250, critic_epochs=20, seed=42)
    assert stats["bc_train_agreement"] >= 0.995
