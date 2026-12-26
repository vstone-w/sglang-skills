# SGLang Ascend contributor guide

Use the [proposal template](../assets/change-plan.md) for both human review and agent-assisted development. Follow the rules of the target revision. This guide is reusable across models, devices, forks and CI setups. It does not establish upstream policy.

## Design before implementation

Start with an observable behavior, a minimal reproducer, a baseline SHA and the behaviors that must remain unchanged. Trace the actual call path, including default and fallback modes. Identify the resource owner, who writes each field, who consumes it, and when shapes, values and lifetimes become fixed.

Try the existing API first. For each gap, name a concrete input and the first consumer whose contract fails. Compare the smallest backend-only change with a shared extension. Choose ownership and semantic correctness first, then minimize shared changes. Submit a file and function level plan before coding. Respect a request for design approval before proceeding.

| What varies | Where it belongs |
| --- | --- |
| Value already known by the caller | Existing arguments or metadata. Derive it once |
| Independent behavior useful to all callers | A parameter with explicit units, preserved defaults and a stable return contract |
| Representation, alignment, dtype or addressing | An existing layout or row descriptor |
| Capacity and allocation | Configurator or spec computes sizes. Pool owns storage |
| Fixed backend implementation | Default class attribute with a backend selection |
| One different behavior inside a shared lifecycle | Narrow override preserving the base invariants |
| Request state and replay | Controller prepares live state. Backend refreshes graph-owned buffers |
| Batching and distributed execution | The scheduler decides batch membership. Keep collective ordering and rank participation consistent, including idle ranks |
| Hardware execution | Use existing operator inputs first. Keep device instructions and scheduling in the backend or kernel |

For instance, if a new packed KV format changes bytes per row, let the existing layout derive storage dtype, alignment and stride. Budgeting and allocation should consume the same descriptor. A second byte table or a flag on each model layer makes future formats harder to integrate.

For a different example, consider adding an Ascend fused residual plus normalization path. The model owns residual ordering and returned values. The backend selects the implementation based on supported inputs. The kernel owns strides, accumulation and writes. Prefer an existing operator interface. If the fused operator mutates a residual still read by another consumer, give the aliasing counterexample and keep that case on the reference path. Check non-contiguous inputs, odd widths, dtype, zero rows and both returned tensors with the original tolerances. Do not change model math to fit the kernel.

Repeat the ownership and reuse check while implementing and again on the final diff. Remove duplicate metadata, pass-through hooks and unnecessary platform tests. Explain every remaining shared change.

## Evidence and review

- Run the smallest relevant existing suite, then cover enabled, disabled and fallback paths. Distinguish static analysis, CPU reference, emulation and hardware results. Include idle ranks, padding, repeated use and shape transitions when applicable.
- Use authorized resources only. Record the software stack, model revision, serving options and effective flags. Keep secrets, internal paths and raw data private. Avoid interfering with shared jobs.
- A smoke request verifies service behavior. Evaluate quality with the agreed dataset, actual generation parameters, valid sample count and raw report. Treat output matching separately from task accuracy.
- Keep workload, routing and cache preparation fixed. Compare baseline and candidate with identical flags before toggling one feature. Report per-seed throughput, latency distribution, errors and independent steady-state decode statistics. Profile separately, verify stage coverage, and count physical streams and device execution intervals.
- The optional [run audit](../scripts/audit_run.py) targets EvalScope GPQA Diamond or native SGLang GSP JSONL. The [graph audit](../scripts/audit_graph.py) expects repeated annotated Ascend prefill steps. A benchmark or model outside these formats needs its own acceptance criteria.
- Validate the final tree using the repository's hooks. Stage only the intended changes. Push and create or update a PR only when authorized. Verify the remote head and report untested cases, raw evidence locations and risks. Inspect the first CI failure before considering any retry.
