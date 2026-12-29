# furiosa-opt-scheduler

Use `solve` to select tensor storage, mappings, transfers and operation priorities.
Use `price` to replay a fixed compiler dump and `verify` to check recorded durations.

```sh
furiosa-opt-scheduler solve --in plan.json --out solved.json
furiosa-opt-scheduler price --dump-visa kernel.visa.json --out report.json
furiosa-opt-scheduler verify --report report.json --measured-us 21.04
```

Set an undecided slot to `null`. The [plan schema](furiosa_opt_scheduler/ir/plan.py)
defines the wire fields. The output `plan` can be submitted again to price the fixed decisions.

The certificate covers the generated finite domain, not arbitrary kernels or silicon time.
Only `price` accepts a compiler dump. `solve` requires a logical plan.
For a logical graph, verification checks the selected plan against the graph and replays its cost.
Search uses a canonical clock per binding. Other issue orders at the same period can replay faster.
For static contraction graphs, the partition search compares representative region schedules.
It ranks tiles by padded work and traffic, then replays a feasible layout and both group boundaries
where available. Carried reductions also compare layouts at decreasing trip counts.
A Scan compares whole-body witnesses with a consistent feedback layout across iterations.
The graph certificate does not prove global optimality over all tiles or engine assignments.
For a plan with undecided slots, verification replays the generated assignments.
The objective is the fluid midpoint rounded to picoseconds. Rate uncertainty is separate.
The array floor assumes the selected output sharding and full utilization, not a feasible schedule.
For a dump with named branches, supply `--arm` bits in declaration order.
For a curve, pass `--points` a JSON array such as `[{"M":128,"L":0,"param":["16=128","24=0"]}]`.
M and L label each point; bindings select the actual work. Supply one duration per point in order.
The dump floor uses issued work at peak rates, including padding. Command and loop times overlap.
Use completion times, not queued trace markers, when checking individual commands.

Storage accepts `"Dram"` as an alias for device DRAM (`"Hbm"`). Rolled layer weights use a plain
axis (such as `Depth`) on a single tensor. On multi-chip plans, replicated tensors map `chip` to
`Broadcast(N)` (`Padding` on `chip` is illegal) and sharded axes split as `A / (A / N)` across
`chip` with `A % (A / N)` in `element`; decided plans target `impl Module for Scheduled<Model>` in
`models/<kind>/<model_type>/schedule.rs`.
