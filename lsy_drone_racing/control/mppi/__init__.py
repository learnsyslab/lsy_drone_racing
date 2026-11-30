"""Building blocks of the MPPI controller in `control/attitude_mppi.py`.

- `dynamics`: the prediction model and the rollout of an action sequence.
- `sampling`: samplers of action sequences around the nominal one.
- `cost`: the racing cost of a rollout.
- `update`: the MPPI update, independent of the model, the sampler and the cost.
- `visualization`: drawing the plan and the perception into the simulator's viewer.

The controller file wires them together. It stays outside this package because the simulation
scripts load controllers by their file in `control/`.
"""
