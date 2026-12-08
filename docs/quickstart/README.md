# Quick start

Install `mjxsim` as described in the [main README](../../README.md), then start
with these independent building blocks.

## Simulation

```python
import mjxsim as mx

cable_spec = mx.cable(count=10, size=0.4, segment_size=0.002)
cable_model = cable_spec.compile()
print(cable_model.nbody, cable_model.ngeom)

pipe_spec = mx.pipe(inner_radius=0.01, outer_radius=0.012, length=0.1)
pipe_model = pipe_spec.compile()
```

`pipe`'s `length` is a **half-length**, matching the MuJoCo geom convention.
The cable is a chain of capsules along local +Y. The root `mjxsim.cable` and
`mjxsim.pipe` use the defaults in `mjxsim.utils.modelling`. The older
`mjxsim.models` functions are also available and preserve their historical,
different contact defaults.

The root namespace also provides `ObjType`, `get_pose`, `set_pose`, and
`set_state` for MJX models and data. For scene assembly and other CPU-side
MuJoCo tools, see the companion [mjsim](https://github.com/vmstavens/mjsim)
project.

## Actions and learning

A diffusion policy needs an explicit action normalization contract. Fixed
bounds should come from the action space or controller, not an arbitrary
subset of demonstrations:

```python
from mjxsim.agents.action_normalization import ActionNormalization

normalization = ActionNormalization.from_bounds(
    low=[-0.02, -0.02],
    high=[0.02, 0.02],
    contract_id="planar-delta-v1",
)
print(normalization.normalize([[0.01, -0.01]]))  # [[ 0.5 -0.5]]
```

Choose a backend explicitly when working with policies and trainers:

```python
from mjxsim.agents.jax import DP_CFG, DiffusionPolicy
from mjxsim.trainers.jax import JaxSequentialTrainer
# Or use mjxsim.agents.torch and mjxsim.trainers.torch.
```

The [examples guide](../../examples/README.md) links to training examples and
benchmarks. The [DRLR2 guide](../jax_drlr2.md) explains how physical and
normalized actions move through replay and policy updates.

## Rapid Motor Adaptation

`RmaSpec` defines the problem-specific dimensions. RMA separates a deployable
observation from privileged factors used for training, and uses a history
encoder for adaptation at deployment. The consuming environment remains
responsible for factor normalization and history collection. See the
[RMA guide](../../mjxsim/rma/README.md) for both framework APIs.

[Documentation](../README.md) · [Main README](../../README.md)
