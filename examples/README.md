# Examples and benchmarks

Run these from the repository root after `uv sync --locked`. Some examples
train models, download datasets, require a display, or depend on local data;
read their module docstrings and options before running them.

## Imitation and representation learning

| Example | Description |
| --- | --- |
| [autoencoder_example.py](autoencoder_example.py) | Train a Torch autoencoder on synthetic state data. |
| [behavior_cloning.py](behavior_cloning.py) | Behavior cloning with demonstrations. |
| [diffusion_policy_state_pushert.py](diffusion_policy_state_pushert.py) | State-based diffusion policy on PushT. |
| [diffusion_policy_vision_pushert.py](diffusion_policy_vision_pushert.py) | Image-conditioned diffusion policy on PushT. |
| [gnn_example.py](gnn_example.py) | Graph-based learning example. |
| [variational_autoencoder_vision_mnist.py](variational_autoencoder_vision_mnist.py) | Vision VAE on MNIST. |

Start with the self-contained autoencoder:

```bash
uv run python examples/autoencoder_example.py
```

## Reinforcement learning and performance

| Example | Description |
| --- | --- |
| [jax_drlr2_playground.py](jax_drlr2_playground.py) | JAX DRLR2 with a playground environment. |
| [benchmark_diffusion_policy_backends.py](benchmark_diffusion_policy_backends.py) | Compare matched JAX and Torch diffusion policy backends. |
| [benchmark_diffusion_policy_training.py](benchmark_diffusion_policy_training.py) | Diffusion policy training benchmark. |

Run benchmark backends in separate processes to avoid competing accelerator
allocators, and compare the reported configuration and synchronization method.
See the [development guide](../docs/development/README.md#accelerators).

## README gallery

[render_readme_gallery.py](render_readme_gallery.py) recreates the cable,
PushT, and DDPM animations used in the main README. It uses scripted controls
for both simulated clips and the DDPM forward-noise equation for the
illustration. It needs an offscreen MuJoCo renderer (for example EGL on Linux):

```bash
MUJOCO_GL=egl SDL_VIDEODRIVER=dummy uv run --no-sync python examples/render_readme_gallery.py
uv run --no-sync python examples/render_readme_banner.py
```

The PushT renderer checks the environment’s success threshold before saving.
The banner renderer uses Inter Black, as in `mjsim`; use `--font` if it is
installed at a different path. Generated assets go to `docs/media/`; both
scripts offer options for alternative paths.

[Documentation](../docs/README.md) · [Main README](../README.md)
