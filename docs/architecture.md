# How the pieces fit together

`mjxsim` supplies reusable models and learning components. A consuming project
still defines its task, observations, reward, domain randomization, training
configuration, and experiment protocol.

```text
MuJoCo model + task environment
        │
        ├── demonstrations ──> sequence dataset ──> diffusion policy
        │                                               │
        └── vectorized rollouts ──> replay ──> RL agent ◀┘
                                           │
                      RMA encoders / distillation ──> deployable policy
```

This is one possible workflow, not a required pipeline. Supervised models,
simulation helpers, RL agents, and RMA components can also be used independently.

## Where to look

| Package | Responsibility |
| --- | --- |
| `mjxsim.utils.modelling`, `mjxsim.models` | MuJoCo spec builders. The two public paths retain different historical contact defaults. |
| `mjxsim.utils.mjx` | Named objects, poses, and state updates for MJX. |
| `mjxsim.datasets` | Demonstration loading and sequence windows. |
| `mjxsim.agents.jax`, `mjxsim.agents.torch` | Backend-specific policy and agent implementations. |
| `mjxsim.trainers.jax`, `mjxsim.trainers.torch` | Supervised and sequential training loops. |
| `mjxsim.rma` | Shared RMA dimension/layout contract and backend-specific components. |
| `research/` | Experiment-specific reference material, outside the installed package. |

Top-level agent modules such as `mjxsim.agents.diffusion_policy_state` are
compatibility imports for Torch. Prefer the explicit backend namespaces in new
code. The lightweight package root resolves its public exports on first access.

## Sequences and actions

Processed sequence datasets memory-map observations and actions. Sequence
starts are generated within each episode, with observation and prediction
horizons configured by the caller. Split by episode before computing
observation statistics so validation observations do not leak into training.

The `ActionNormalization` contract describes physical action limits and their
mapping to `[-1, 1]`. A JAX diffusion policy's loss expects physical training
actions and normalizes them using this contract. Its sampling method can return
physical or normalized actions; make the chosen domain explicit at boundaries.
The [DRLR2 guide](jax_drlr2.md#action-domain-contract) describes the replay and
critic conventions. Do not mix dataset-derived ranges with a fixed controller
contract without checking their compatibility.

For JAX sampling, pass a fresh split PRNG key for each independent sample. If
`rng` is omitted, the policy uses its stored key; repeated calls with the same
parameters and observations therefore reuse that key.

## Training and performance

The JAX sequential trainer has two deliberately explicit modes:

- `compatibility` follows skrl agent hooks and can work with existing agents.
- `compiled` requires a functional `CompiledTrainingKernel` and stages chunks
  of rollout and update work. It does not silently convert an arbitrary agent.

A vector step advances all environments once; transition counts multiply those
steps by the number of environments. JAX dispatch is asynchronous, so synchronize
before recording elapsed time, and separate compilation/warmup from steady-state
measurements. The benchmark scripts demonstrate these concerns.

## RMA boundaries

An `RmaSpec` defines observation, action, privileged factor, latent, and history
dimensions. Phase 1 can condition the actor on privileged factors; Phase 2 trains
an adaptation encoder to estimate the latent from observation/action history.
The deployed actor and adaptation encoder do not need privileged factors.
Environment-specific factor extraction, normalization, and history collection
belong to the consuming task. See the [RMA guide](../mjxsim/rma/README.md).

[Documentation](README.md) · [Main README](../README.md)
