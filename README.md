<h1><img src="docs/media/readme-banner.webp" alt="mjxsim — animated wordmark with cable dynamics, PushT and diffusion" width="100%"></h1>

Build robot-learning experiments with MuJoCo, MJX, JAX, and PyTorch. **mjxsim**
brings simulation helpers, imitation and reinforcement learning, and Rapid Motor
Adaptation together in a reusable Python package.

- **Simulate:** build segmented cables and pipes, and work with batched MJX state and poses.
- **Learn from demonstrations:** train state and vision diffusion policies and other supervised models.
- **Improve policies:** use imitation-bootstrapped reinforcement learning, replay, and trainers.
- **Adapt:** compose privileged and history encoders for Rapid Motor Adaptation (RMA).

[Quick start](docs/quickstart/README.md) · [Examples](examples/README.md) · [Documentation](docs/README.md) · [Architecture](docs/architecture.md) · [Development](docs/development/README.md)

## Explore in motion

<table width="100%">
  <tr>
    <td width="33%"><a href="docs/quickstart/README.md#simulation"><img src="docs/media/cable-dynamics-warm.gif" alt="A segmented MuJoCo cable swings from a moving anchor" width="100%"></a><br><b>Simulate deformable objects</b><br>Build a cable and let physics bring it to life.</td>
    <td width="33%"><a href="examples/diffusion_policy_state_pushert.py"><img src="docs/media/pusht-success.gif" alt="A scripted pusher aligns a T-shaped block with the target and reaches 98 percent coverage" width="100%"></a><br><b>Learn from demonstrations</b><br>Turn observations and actions into policies.</td>
    <td width="33%"><a href="docs/architecture.md#sequences-and-actions"><img src="docs/media/diffusion-noising-warm.gif" alt="An illustration of noise being added to an action sequence with a DDPM schedule" width="100%"></a><br><b>Model action sequences</b><br>Explore how diffusion policies learn from noisy actions.</td>
  </tr>
</table>

The cable and PushT clips show simulated physics with scripted motion. The
PushT rollout reaches the environment’s success threshold. The third clip
illustrates the DDPM forward noising process; it is not a trained policy rollout. [Recreate the gallery](examples/render_readme_gallery.py).

## Get started

Requires **Python 3.11**. Install [uv](https://docs.astral.sh/uv/) and add the
package to a project:

```bash
uv add "mjxsim @ git+https://github.com/vmstavens/mjxsim.git"
```

Or try it from this checkout:

```bash
git clone https://github.com/vmstavens/mjxsim.git
cd mjxsim
uv sync --locked
uv run python examples/autoencoder_example.py
```

The example trains an autoencoder on synthetic state observations and writes a
checkpoint to `runs/`. For a minimal introduction to model building, action
normalization, and the backend namespaces, see the [quick start](docs/quickstart/README.md).

```python
import mjxsim as mx
from mjxsim.agents.action_normalization import ActionNormalization
from mjxsim.rma import RmaSpec

# Build and compile a segmented MuJoCo cable.
model = mx.cable(count=10, size=0.4, segment_size=0.002).compile()

# Give a policy explicit, task-specific physical action bounds.
actions = ActionNormalization.from_bounds(
    low=[-0.02, -0.02], high=[0.02, 0.02], contract_id="planar-delta-v1"
)

# Describe observations, privileged factors, and history for RMA.
spec = RmaSpec(observation_dim=12, action_dim=2, factor_dim=3, history_len=32)
```

## Explore the toolkit

| Area | What is included | Start here |
| --- | --- | --- |
| **Simulation** | Cable and pipe models; pose, state, and object helpers for MJX | [Quick start](docs/quickstart/README.md#simulation) |
| **Imitation** | JAX and Torch state diffusion policies; Torch vision diffusion policy; supervised trainers | [Examples](examples/README.md#imitation-and-representation-learning) |
| **Reinforcement** | DRLR2 in JAX and Torch; Torch DRLR and IBRL, including TD3 variants | [JAX DRLR2 guide](docs/jax_drlr2.md) · [IBRL guide](docs/ibrl.md) |
| **Adaptation** | Framework-neutral RMA layouts, encoders, distillation, and deployment in JAX and Torch | [RMA guide](mjxsim/rma/README.md) |
| **Data** | Episode-safe processed sequences, demonstration and PushT datasets | [Data guide](docs/README.md#data-and-action-contracts) |

Use explicit backend imports when choosing an implementation:

```python
from mjxsim.agents.jax import DiffusionPolicy as JaxDiffusionPolicy
from mjxsim.agents.torch import DiffusionPolicy as TorchDiffusionPolicy
```

The historical `mjxsim.DiffusionPolicy` and `mjxsim.agents.DiffusionPolicy`
names refer to the Torch implementation. The root namespace resolves exports
lazily, so importing `mjxsim` alone does not initialize either backend.

## Accelerators

The default dependencies do not select a CUDA release. Choose a JAX CUDA build
and a PyTorch build compatible with the machine's driver; see the
[development guide](docs/development/README.md#accelerators) for setup and
reproducibility notes. JAX compilation and device transfers affect benchmark
results: warm up compiled functions and synchronize before timing them.

## Project layout

```text
mjxsim/       Reusable package: agents, datasets, environments, RMA, trainers, utilities
examples/     Runnable demonstrations and benchmarks
docs/         Quick start, component guides, and development notes
research/     Research-specific reference material and reproduction tooling
tests/        Package and behavior tests
```

The wheel contains the `mjxsim` package. Research material, examples, and
tests remain in the repository and source distribution.

## License

[MIT](LICENSE)
