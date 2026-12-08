from __future__ import annotations

import torch

from mjxsim.agents.privileged_autoencoder import (
    PRIVILEGED_AUTOENCODER_CFG,
    PrivilegedAutoencoderAgent,
)


def test_privileged_autoencoder_update_and_inference_shapes() -> None:
    config = PRIVILEGED_AUTOENCODER_CFG(
        privileged_dim=3,
        observation_dim=2,
        latent_dim=4,
        hidden_dims=[8],
    )
    agent = PrivilegedAutoencoderAgent(device="cpu", config=config)
    batch = {
        "obs": torch.randn(5, 2),
        "privileged": torch.randn(5, 3),
    }

    loss = agent._update(batch)
    prediction, info = agent.act(batch)

    assert loss.ndim == 0
    assert prediction.shape == (5, 3)
    assert info["latent"].shape == (5, 4)
    assert "latent_distillation_loss" in agent._last_loss_info


def test_privileged_autoencoder_tuple_batch_and_save_load(tmp_path) -> None:
    stats = {
        "obs": {
            "min": torch.tensor([0.0, -1.0]),
            "max": torch.tensor([10.0, 1.0]),
        },
        "privileged": {
            "min": torch.tensor([-2.0, 2.0, 4.0]),
            "max": torch.tensor([2.0, 6.0, 8.0]),
        },
    }
    config = PRIVILEGED_AUTOENCODER_CFG(
        privileged_dim=3,
        observation_dim=2,
        latent_dim=2,
        hidden_dims=[4],
    )
    agent = PrivilegedAutoencoderAgent(device="cpu", config=config, stats=stats)
    observations = torch.tensor([[5.0, 1.0]])
    privileged = torch.tensor([[0.0, 4.0, 8.0]])

    loss = agent._update(observations, privileged)
    path = tmp_path / "privileged_autoencoder.pt"
    agent.is_trained = True
    agent.save(path.as_posix())
    loaded = PrivilegedAutoencoderAgent.load(path.as_posix(), device="cpu")

    assert loss.ndim == 0
    assert loaded.is_trained is True
    assert loaded.model.training is False
    assert torch.allclose(
        loaded._normalize_observations(observations),
        torch.tensor([[0.0, 1.0]]),
    )
    assert torch.allclose(
        loaded._normalize_privileged(privileged),
        torch.tensor([[0.0, 0.0, 1.0]]),
    )


def test_privileged_autoencoder_lazy_exports() -> None:
    import mjxsim
    import mjxsim.agents as agents

    assert "PrivilegedAutoencoderAgent" in mjxsim.__all__
    assert agents.PrivilegedAutoencoderAgent.__name__ == "PrivilegedAutoencoderAgent"
    assert mjxsim.PrivilegedAutoencoder.__name__ == "PrivilegedAutoencoder"
