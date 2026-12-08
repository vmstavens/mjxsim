# mjxsim documentation

Choose a starting point for building simulations and learning policies.

| Guide | What it covers |
| --- | --- |
| [Quick start](quickstart/README.md) | Build a model, define action bounds, and choose a backend. |
| [Architecture](architecture.md) | How environments, data, agents, trainers, and RMA fit together. |
| [Examples](../examples/README.md) | Runnable examples and performance benchmarks. |
| [JAX DRLR2](jax_drlr2.md) | Reinforcement learning, replay, and action domains. |
| [IBRL](ibrl.md) | Imitation-bootstrapped reinforcement learning. |
| [Rapid Motor Adaptation](../mjxsim/rma/README.md) | RMA observations, training, and deployment in JAX and Torch. |
| [Development](development/README.md) | Installation, tests, builds, and accelerator setup. |
| [Research reference](../research/drlr_rma_sparse/README.md) | Sparse DRLR(DP) + RMA reproduction and reference configurations. |

## Data and action contracts

`mjxsim.datasets.processed_sequences.ProcessedSequenceDataset` loads processed
`states.npy`, `actions.npy`, `episode_ends.npy`, and a JSON manifest using
memory mapping. It splits by episode and produces windows without crossing
trajectory boundaries.

`mjxsim.agents.action_normalization.ActionNormalization` records the physical
action bounds used to map actions into `[-1, 1]`. Prefer fixed bounds from the
actual task or controller over bounds inferred from a particular dataset. Use
the same contract during training, replay, evaluation, and deployment; see the
[JAX DRLR2 guide](jax_drlr2.md#action-domain-contract).

[Main README](../README.md)
