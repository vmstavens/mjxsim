"""Train a privileged autoencoder on paired synthetic observations.

This is a small stand-alone example of privileged latent distillation:

    deployable / reduced observations -> student encoder -> latent
    privileged observations -> privileged encoder -> stop-gradient latent target
    latent -> decoder -> reconstructed privileged state

Run:
    uv run python examples/privileged_autoencoder_synthetic.py --epochs 20
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from skrl.agents.torch.base import ExperimentCfg
from torch.utils.data import DataLoader, TensorDataset

from agents.privileged_autoencoder import (
    PRIVILEGED_AUTOENCODER_CFG,
    PrivilegedAutoencoderAgent,
)
from trainers.supervised_trainer import SupervisedTrainer, SupervisedTrainerCfg

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def make_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def make_dataset(num_samples: int, seed: int) -> TensorDataset:
    """Create paired reduced observations and privileged states.

    Think of the privileged state as object pose/velocity available during
    training, while the reduced observation is a noisy deployable sensor signal.
    """
    generator = torch.Generator().manual_seed(seed)
    theta = torch.rand(num_samples, 1, generator=generator) * 2.0 * torch.pi - torch.pi
    radius = 0.7 + 0.6 * torch.rand(num_samples, 1, generator=generator)
    velocity = torch.randn(num_samples, 1, generator=generator) * 0.25

    privileged = torch.cat(
        (
            radius * torch.cos(theta),
            radius * torch.sin(theta),
            velocity,
        ),
        dim=1,
    )

    sensor_noise = 0.04 * torch.randn(num_samples, 3, generator=generator)
    observations = torch.cat(
        (
            torch.sin(theta),
            torch.cos(theta),
            radius + 0.35 * velocity,
        ),
        dim=1,
    )
    observations = observations + sensor_noise
    return TensorDataset(observations, privileged)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-samples", type=int, default=4096)
    parser.add_argument("--latent-dim", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--eval-frequency", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path(__file__).parent / ".runs" / "privileged_autoencoder",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    run_dir = args.run_dir
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    cfg = PRIVILEGED_AUTOENCODER_CFG(
        privileged_dim=3,
        observation_dim=3,
        latent_dim=args.latent_dim,
        hidden_dims=[args.hidden_dim, args.hidden_dim],
        learning_rate=args.learning_rate,
        latent_distillation_weight=1.0,
        privileged_reconstruction_weight=1.0,
        student_reconstruction_weight=1.0,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
    )
    cfg.experiment = ExperimentCfg(
        directory=run_dir.as_posix(),
        experiment_name="privileged_autoencoder_synthetic",
        write_interval=1,
        checkpoint_interval=0,
        wandb=False,
    )

    trainer_cfg = SupervisedTrainerCfg(
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        eval_frequency=args.eval_frequency,
        write_interval=1,
        experiment=cfg.experiment,
    )

    device = make_device()
    logger.info("Using device: %s", device)

    dataset = make_dataset(num_samples=args.num_samples, seed=args.seed)
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    agent = PrivilegedAutoencoderAgent(device=device, config=cfg)

    def callback(epoch: int, train_loss: float, val_loss: float | None = None) -> None:
        logger.info("epoch=%s train_loss=%.6f", epoch, train_loss)
        agent.save((model_dir / "latest_model.pth").as_posix())

    trainer = SupervisedTrainer(
        agent=agent,
        trainer_config=trainer_cfg,
        train_loader=train_loader,
        callback_fn=callback,
    )
    trainer.train()

    agent.set_mode("eval")
    observations, privileged = dataset[:5]
    predicted_privileged, info = agent.act(observations.to(device))
    privileged_latent = agent.encode_privileged(privileged.to(device))

    logger.info("student latent shape: %s", tuple(info["latent"].shape))
    logger.info("privileged latent shape: %s", tuple(privileged_latent.shape))
    logger.info("first target privileged state: %s", privileged[0].tolist())
    logger.info("first predicted privileged state: %s", predicted_privileged[0].cpu().tolist())


if __name__ == "__main__":
    main()
