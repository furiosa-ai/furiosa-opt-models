# furiosa-opt-scheduler

Use `solve-plan` to select tensor storage, mappings, transfers and operation priorities.
Use `optimize-visa` to price a compiler dump and choose its named branches.

```sh
furiosa-opt-scheduler solve-plan --in plan.json --out solved.json
furiosa-opt-scheduler optimize-visa --visa kernel.visa.json --report-out decision.json
```

Set an undecided slot to `null`. The [plan schema](furiosa_opt_scheduler/ir/plan.py)
defines the wire fields. The output `plan` can be submitted again to price the fixed decisions.

The certificate covers the generated finite domain, not arbitrary kernels or silicon time.
An embedded capture restricts the domain to the dump's named choices and declared priority shifts.
The caller supplies the correspondence between logical operations and dump scopes.
Verification replays every assignment, so the cost grows as the product of the domain sizes.
The objective is the fluid midpoint rounded to picoseconds. Rate uncertainty is separate.
`optimize-visa` may fold repeated loops and use heuristic search; its report is not a proof.
