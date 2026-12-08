"""Privileged autoencoder agents for latent distillation."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from skrl.agents.torch.base import Agent, AgentCfg, ExperimentCfg, Model

from .variational_autoencoder import ModuleWrapper, _batch_value, _resolve_device


@dataclasses.dataclass(kw_only=True)
class PRIVILEGED_AUTOENCODER_CFG(AgentCfg):
    """Configuration for a privileged latent distillation autoencoder."""

    privileged_dim: int = 0
    """Dimension of privileged observations reconstructed by the decoder."""

    observation_dim: int = 0
    """Dimension of deployable/reduced observations consumed by the student."""

    latent_dim: int = 16
    """Dimension of the shared latent vector."""

    hidden_dims: list[int] = dataclasses.field(default_factory=lambda: [256, 256])
    """Hidden layer sizes for encoders and decoder."""

    reconstruction_loss: str = "mse"
    """Reconstruction loss: ``"mse"``, ``"l1"``, or ``"smooth_l1"``."""

    reduction: str = "mean"
    """Loss reduction used for reconstruction and distillation terms."""

    privileged_reconstruction_weight: float = 1.0
    """Weight for reconstructing privileged inputs from privileged latents."""

    latent_distillation_weight: float = 1.0
    """Weight for matching student latents to stop-gradient privileged latents."""

    student_reconstruction_weight: float = 1.0
    """Weight for reconstructing privileged inputs from student latents."""

    learning_rate: float = 1e-4
    """Learning rate for the optimizer."""

    weight_decay: float = 0.0
    """Weight decay for the optimizer."""

    batch_size: int = 128
    """Default supervised dataloader batch size."""

    num_workers: int = 0
    """Default number of supervised dataloader workers."""

    num_epochs: int = 100
    """Default number of supervised training epochs."""

    experiment: ExperimentCfg = dataclasses.field(
        default_factory=lambda: ExperimentCfg(
            write_interval=500,
            checkpoint_interval=1000,
        )
    )
    """Experiment settings."""

    def expand(self) -> None:
        super().expand()
        if self.privileged_dim <= 0:
            raise ValueError("privileged_dim must be a positive integer")
        if self.observation_dim <= 0:
            raise ValueError("observation_dim must be a positive integer")
        if self.latent_dim <= 0:
            raise ValueError("latent_dim must be a positive integer")
        if not self.hidden_dims:
            raise ValueError("hidden_dims must contain at least one layer size")
        if self.reconstruction_loss not in {"mse", "l1", "smooth_l1"}:
            raise ValueError("reconstruction_loss must be 'mse', 'l1', or 'smooth_l1'")
        if self.reduction not in {"sum", "mean"}:
            raise ValueError("reduction must be 'sum' or 'mean'")


PAE_CFG = PRIVILEGED_AUTOENCODER_CFG
PRIVILEGED_AUTOENCODER_DEFAULT_CONFIG = PRIVILEGED_AUTOENCODER_CFG(
    privileged_dim=1,
    observation_dim=1,
)


class MLPProjector(nn.Module):
    """MLP mapping a vector input to a vector output."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: list[int],
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(in_dim, hidden_dim), nn.ReLU()])
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PrivilegedAutoencoder(nn.Module):
    """Two-encoder autoencoder for privileged latent distillation."""

    def __init__(self, config: PRIVILEGED_AUTOENCODER_CFG) -> None:
        super().__init__()
        self.config = copy.deepcopy(config)
        self.config.expand()
        self.privileged_encoder = MLPProjector(
            input_dim=self.config.privileged_dim,
            output_dim=self.config.latent_dim,
            hidden_dims=self.config.hidden_dims,
        )
        self.student_encoder = MLPProjector(
            input_dim=self.config.observation_dim,
            output_dim=self.config.latent_dim,
            hidden_dims=self.config.hidden_dims,
        )
        self.decoder = MLPProjector(
            input_dim=self.config.latent_dim,
            output_dim=self.config.privileged_dim,
            hidden_dims=list(reversed(self.config.hidden_dims)),
        )
        self.output_shape = (self.config.privileged_dim,)

    def forward(
        self,
        observations: torch.Tensor | None = None,
        privileged: torch.Tensor | None = None,
        x: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        if observations is None:
            observations = x

        privileged_latent = None
        privileged_reconstruction = None
        if privileged is not None:
            privileged_latent = self.privileged_encoder(privileged)
            privileged_reconstruction = self.decoder(privileged_latent)

        student_latent = None
        student_reconstruction = None
        if observations is not None:
            student_latent = self.student_encoder(observations)
            student_reconstruction = self.decoder(student_latent)

        return {
            "privileged_latent": privileged_latent,
            "student_latent": student_latent,
            "privileged_reconstruction": privileged_reconstruction,
            "student_reconstruction": student_reconstruction,
        }

    def encode_privileged(self, privileged: torch.Tensor) -> torch.Tensor:
        return self.privileged_encoder(privileged)

    def encode(self, observations: torch.Tensor) -> torch.Tensor:
        return self.student_encoder(observations)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent)

    def predict_privileged(self, observations: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.student_encoder(observations))


def _regression_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    loss_type: str,
    reduction: str,
) -> torch.Tensor:
    if loss_type == "mse":
        return F.mse_loss(pred, target, reduction=reduction)
    if loss_type == "l1":
        return F.l1_loss(pred, target, reduction=reduction)
    if loss_type == "smooth_l1":
        return F.smooth_l1_loss(pred, target, reduction=reduction)
    raise ValueError("reconstruction_loss must be 'mse', 'l1', or 'smooth_l1'")


def privileged_autoencoder_loss(
    outputs: Mapping[str, torch.Tensor | None],
    privileged: torch.Tensor,
    *,
    reconstruction_loss: str = "mse",
    reduction: str = "mean",
    privileged_reconstruction_weight: float = 1.0,
    latent_distillation_weight: float = 1.0,
    student_reconstruction_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute reconstruction and latent distillation losses."""
    privileged_latent = outputs["privileged_latent"]
    student_latent = outputs["student_latent"]
    privileged_reconstruction = outputs["privileged_reconstruction"]
    student_reconstruction = outputs["student_reconstruction"]

    if privileged_latent is None or privileged_reconstruction is None:
        raise ValueError("privileged outputs are required to compute the loss")
    if student_latent is None or student_reconstruction is None:
        raise ValueError("student outputs are required to compute the loss")

    privileged_reconstruction_loss = _regression_loss(
        privileged_reconstruction,
        privileged,
        loss_type=reconstruction_loss,
        reduction=reduction,
    )
    latent_distillation_loss = F.mse_loss(
        student_latent,
        privileged_latent.detach(),
        reduction=reduction,
    )
    student_reconstruction_loss = _regression_loss(
        student_reconstruction,
        privileged,
        loss_type=reconstruction_loss,
        reduction=reduction,
    )

    loss = (
        privileged_reconstruction_weight * privileged_reconstruction_loss
        + latent_distillation_weight * latent_distillation_loss
        + student_reconstruction_weight * student_reconstruction_loss
    )
    return loss, {
        "privileged_reconstruction_loss": privileged_reconstruction_loss.detach(),
        "latent_distillation_loss": latent_distillation_loss.detach(),
        "student_reconstruction_loss": student_reconstruction_loss.detach(),
    }


class PrivilegedAutoencoderAgent(Agent):
    """skrl-compatible supervised agent for privileged latent distillation."""

    observation_keys = (
        "observations",
        "observation",
        "obs",
        "states",
        "state",
        "sensor",
        "sensors",
        "reduced",
        "inputs",
        "x",
    )
    privileged_keys = (
        "privileged",
        "privileged_obs",
        "privileged_observations",
        "privileged_state",
        "privileged_states",
        "targets",
        "target",
        "full_state",
        "full_states",
        "y",
    )

    def __init__(
        self,
        models: dict[str, Model | nn.Module] | None = None,
        device: str | torch.device | None = "cuda",
        observation_space=None,
        action_space=None,
        memory=None,
        config: PRIVILEGED_AUTOENCODER_CFG | None = None,
        stats: dict[str, Any] | None = None,
    ) -> None:
        self.device = _resolve_device(device)
        if config is None:
            config = self.default_config()
        _config = copy.deepcopy(config)
        _config.expand()
        self.config = _config
        self.stats = stats
        self._learning_rate = _config.learning_rate
        self._weight_decay = _config.weight_decay
        self._reconstruction_loss = _config.reconstruction_loss
        self._reduction = _config.reduction
        self._privileged_reconstruction_weight = (
            _config.privileged_reconstruction_weight
        )
        self._latent_distillation_weight = _config.latent_distillation_weight
        self._student_reconstruction_weight = _config.student_reconstruction_weight

        if models is None:
            models = {"model": PrivilegedAutoencoder(_config)}
        self.models = {
            key: value
            if isinstance(value, Model)
            else ModuleWrapper(
                value,
                device=self.device,
                observation_space=observation_space,
                action_space=action_space,
            )
            for key, value in models.items()
        }
        self.model = self.models["model"]

        super().__init__(
            cfg=self.config,
            models=self.models,
            memory=memory,
            observation_space=observation_space,
            action_space=action_space,
            device=self.device,
        )

        self.optimizer: torch.optim.Optimizer | None = None
        self.configure_optimizers()
        self.checkpoint_modules = {
            "privileged_autoencoder": self.model,
            "optimizer": self.optimizer,
        }
        self.is_trained = False
        self.enable_training_mode(True)

    @classmethod
    def default_config(cls) -> PRIVILEGED_AUTOENCODER_CFG:
        return PRIVILEGED_AUTOENCODER_CFG(privileged_dim=1, observation_dim=1)

    def init(self, trainer_cfg: dict[str, Any] | None = None) -> None:
        self.enable_training_mode(True)
        super().init(trainer_cfg=trainer_cfg)

    def pre_interaction(self, *, timestep: int, timesteps: int) -> None:
        pass

    def post_interaction(self, *, timestep: int, timesteps: int) -> None:
        pass

    def update(self, *, timestep: int, timesteps: int) -> None:
        pass

    def configure_optimizers(self) -> None:
        if self.optimizer is None:
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self._learning_rate,
                weight_decay=self._weight_decay,
            )

    def _stats_for(self, *keys: str) -> Mapping[str, Any] | None:
        if self.stats is None:
            return None
        for key in keys:
            if key in self.stats:
                return self.stats[key]
        if "min" in self.stats and "max" in self.stats:
            return self.stats
        return None

    def _normalize_with_stats(
        self,
        x: torch.Tensor,
        stats: Mapping[str, Any] | None,
        enabled: bool | None,
    ) -> torch.Tensor:
        if stats is None:
            do_normalize = False
        else:
            do_normalize = enabled if enabled is not None else True
        if not do_normalize:
            return x

        min_val = torch.as_tensor(stats["min"], device=x.device, dtype=x.dtype)
        max_val = torch.as_tensor(stats["max"], device=x.device, dtype=x.dtype)
        range_val = max_val - min_val
        range_val = torch.where(range_val == 0, torch.ones_like(range_val), range_val)
        return 2.0 * (x - min_val) / range_val - 1.0

    def _unnormalize_with_stats(
        self,
        x: torch.Tensor,
        stats: Mapping[str, Any] | None,
        enabled: bool | None,
    ) -> torch.Tensor:
        if stats is None:
            do_unnormalize = False
        else:
            do_unnormalize = enabled if enabled is not None else True
        if not do_unnormalize:
            return x

        min_val = torch.as_tensor(stats["min"], device=x.device, dtype=x.dtype)
        max_val = torch.as_tensor(stats["max"], device=x.device, dtype=x.dtype)
        range_val = max_val - min_val
        range_val = torch.where(range_val == 0, torch.ones_like(range_val), range_val)
        return 0.5 * (x + 1.0) * range_val + min_val

    def _normalize_observations(
        self, observations: torch.Tensor, normalize_obs: bool | None = None
    ) -> torch.Tensor:
        stats = self._stats_for("observations", "observation", "obs", "states")
        return self._normalize_with_stats(observations, stats, normalize_obs)

    def _normalize_privileged(
        self, privileged: torch.Tensor, normalize_privileged: bool | None = None
    ) -> torch.Tensor:
        stats = self._stats_for(
            "privileged",
            "privileged_obs",
            "privileged_observations",
            "privileged_state",
            "privileged_states",
            "target",
            "targets",
        )
        return self._normalize_with_stats(privileged, stats, normalize_privileged)

    def _unnormalize_privileged(
        self, privileged: torch.Tensor, unnormalize_privileged: bool | None = None
    ) -> torch.Tensor:
        stats = self._stats_for(
            "privileged",
            "privileged_obs",
            "privileged_observations",
            "privileged_state",
            "privileged_states",
            "target",
            "targets",
        )
        return self._unnormalize_with_stats(
            privileged,
            stats,
            unnormalize_privileged,
        )

    def _coerce_training_batch(
        self,
        inputs: torch.Tensor | Mapping[str, Any],
        targets: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(inputs, Mapping):
            observations = _batch_value(inputs, *self.observation_keys)
            privileged = _batch_value(inputs, *self.privileged_keys)
        else:
            if targets is None:
                raise ValueError(
                    "targets must contain privileged observations when inputs "
                    "is not a mapping"
                )
            observations = inputs
            privileged = targets

        observations = torch.as_tensor(
            observations,
            device=self.device,
            dtype=torch.float32,
        )
        privileged = torch.as_tensor(
            privileged,
            device=self.device,
            dtype=torch.float32,
        )
        return observations, privileged

    def _coerce_observations(
        self,
        observations: torch.Tensor | Mapping[str, Any],
    ) -> torch.Tensor:
        if isinstance(observations, Mapping):
            observations = _batch_value(observations, *self.observation_keys)
        return torch.as_tensor(observations, device=self.device, dtype=torch.float32)

    def _coerce_privileged(
        self,
        privileged: torch.Tensor | Mapping[str, Any],
    ) -> torch.Tensor:
        if isinstance(privileged, Mapping):
            privileged = _batch_value(privileged, *self.privileged_keys)
        return torch.as_tensor(privileged, device=self.device, dtype=torch.float32)

    def _update(
        self,
        inputs: torch.Tensor | Mapping[str, Any],
        targets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Perform one supervised privileged autoencoder training step."""
        observations, privileged = self._coerce_training_batch(inputs, targets)
        observations = self._normalize_observations(observations)
        privileged = self._normalize_privileged(privileged)

        outputs = self.model.act(
            {"observations": observations, "privileged": privileged}
        )[0]
        loss, loss_info = privileged_autoencoder_loss(
            outputs,
            privileged,
            reconstruction_loss=self._reconstruction_loss,
            reduction=self._reduction,
            privileged_reconstruction_weight=self._privileged_reconstruction_weight,
            latent_distillation_weight=self._latent_distillation_weight,
            student_reconstruction_weight=self._student_reconstruction_weight,
        )

        if self.model.training:
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        self._last_loss_info = loss_info
        return loss.detach()

    def train_step(self, batch: Mapping[str, Any] | tuple[Any, Any]) -> float:
        self.enable_training_mode(True)
        if isinstance(batch, Mapping):
            loss = self._update(batch)
        else:
            loss = self._update(batch[0], batch[1])
        return float(loss.item())

    @torch.no_grad()
    def act(
        self,
        observations: torch.Tensor | Mapping[str, Any] | None = None,
        states: torch.Tensor | Mapping[str, Any] | None = None,
        *,
        timestep: int = 0,
        timesteps: int = 0,
        role: str = "policy",
        normalize_obs: bool | None = None,
        unnormalize_privileged: bool | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        observations = observations if observations is not None else states
        if observations is None:
            raise ValueError("observations or states must be provided")
        obs = self._coerce_observations(observations)
        obs = self._normalize_observations(obs, normalize_obs=normalize_obs)
        outputs = self.model.act({"observations": obs})[0]
        prediction = outputs["student_reconstruction"]
        latent = outputs["student_latent"]
        if prediction is None or latent is None:
            raise RuntimeError("student branch did not produce outputs")
        prediction = self._unnormalize_privileged(
            prediction,
            unnormalize_privileged,
        )
        return prediction, {"latent": latent}

    @torch.no_grad()
    def encode(
        self,
        observations: torch.Tensor | Mapping[str, Any],
        normalize_obs: bool | None = None,
    ) -> torch.Tensor:
        obs = self._coerce_observations(observations)
        obs = self._normalize_observations(obs, normalize_obs=normalize_obs)
        module = self.model._unwrapped_module
        return module.encode(obs)

    @torch.no_grad()
    def encode_privileged(
        self,
        privileged: torch.Tensor | Mapping[str, Any],
        normalize_privileged: bool | None = None,
    ) -> torch.Tensor:
        priv = self._coerce_privileged(privileged)
        priv = self._normalize_privileged(
            priv,
            normalize_privileged=normalize_privileged,
        )
        module = self.model._unwrapped_module
        return module.encode_privileged(priv)

    @torch.no_grad()
    def reconstruct_privileged(
        self,
        privileged: torch.Tensor | Mapping[str, Any],
        normalize_privileged: bool | None = None,
        unnormalize_privileged: bool | None = None,
    ) -> torch.Tensor:
        priv = self._coerce_privileged(privileged)
        priv = self._normalize_privileged(
            priv,
            normalize_privileged=normalize_privileged,
        )
        module = self.model._unwrapped_module
        reconstruction = module.decode(module.encode_privileged(priv))
        return self._unnormalize_privileged(
            reconstruction,
            unnormalize_privileged=unnormalize_privileged,
        )

    @torch.no_grad()
    def predict_privileged(
        self,
        observations: torch.Tensor | Mapping[str, Any],
        normalize_obs: bool | None = None,
        unnormalize_privileged: bool | None = None,
    ) -> torch.Tensor:
        prediction, _ = self.act(
            observations=observations,
            normalize_obs=normalize_obs,
            unnormalize_privileged=unnormalize_privileged,
        )
        return prediction

    def eval(self) -> None:
        self.model.eval()

    def train(self) -> None:
        self.model.train()

    def set_mode(self, mode: str) -> None:
        if mode == "train":
            self.train()
        elif mode == "eval":
            self.eval()
        else:
            raise ValueError(f"Unsupported mode: {mode}")

    def enable_training_mode(
        self, enabled: bool = True, *, apply_to_models: bool = False
    ) -> None:
        super().enable_training_mode(enabled, apply_to_models=False)
        if enabled:
            self.train()
        else:
            self.eval()

    def to(self, device: str | torch.device = "cuda"):
        self.device = _resolve_device(device)
        for model in self.models.values():
            model.to(self.device)
        return self

    def save(self, path: str) -> None:
        """Save model weights, optimizer state, normalization stats, and config."""
        checkpoint = {
            "agent_class": self.__class__.__name__,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict()
            if self.optimizer
            else None,
            "config": self.config,
            "is_trained": self.is_trained,
            "stats": self.stats,
        }
        torch.save(checkpoint, path)

    @classmethod
    def load(
        cls,
        path: str,
        device: str | torch.device | None = None,
        stats: dict[str, Any] | None = None,
    ) -> "PrivilegedAutoencoderAgent":
        """Load a privileged autoencoder agent from a checkpoint."""
        device = _resolve_device(device)
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        config = checkpoint["config"]
        if not isinstance(config, PRIVILEGED_AUTOENCODER_CFG):
            raise TypeError(
                "Checkpoint config is not a PRIVILEGED_AUTOENCODER_CFG instance"
            )
        models = {"model": PrivilegedAutoencoder(config)}
        agent = cls(
            models=models,
            device=device,
            config=config,
            stats=checkpoint.get("stats") if stats is None else stats,
        )
        agent.model.load_state_dict(checkpoint["model_state_dict"])

        if checkpoint["optimizer_state_dict"]:
            agent.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        agent.is_trained = checkpoint.get("is_trained", False)
        agent.enable_training_mode(False)
        return agent


PrivilegedAutoEncoder = PrivilegedAutoencoder
PriviledgedAutoencoder = PrivilegedAutoencoder
PriviledgedAutoencoderAgent = PrivilegedAutoencoderAgent
PRIVILEDGED_AUTOENCODER_CFG = PRIVILEGED_AUTOENCODER_CFG
