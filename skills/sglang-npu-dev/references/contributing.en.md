# SGLang contributor guide with Ascend integration checks

Use the [proposal template](../assets/change-plan.md) for both human review and agent-assisted development. Follow the rules of the target revision. This guide is reusable across models, devices, forks and CI setups. It does not establish upstream policy.

## Locate the change

Use the [SGLang subsystem map](sglang-map.md) to trace the serving path on the target revision. A typical Python generation request passes through protocol adaptation, tokenization and IPC, scheduling, a worker and model runner, model execution and sampling, then output processing and request retirement. Trace the real path separately for an offline Engine, Rust service, split prefill and decode, embeddings, multimodal inputs or diffusion.

| Change | Find the first owner | Check at the boundary |
| --- | --- | --- |
| API or router | Protocol adapters, router workers and routing policies | Old clients, defaults, streaming, retries, cancellation and duplicate delivery |
| Scheduling or cache | Request state, scheduler, batch mapping, allocator and storage | Reordering, preemption, recovery, lifetime of async copies and exactly one release |
| Loading, quantization or adapters | Loader, format descriptor, model, per-rank update and adapter selection | Checkpoint compatibility, sharding, stale state, partial failures and rollback |
| Distributed execution | Parallel groups, routing, expert dispatch and combine | Idle ranks, consistent collective order, skew and inverse mappings |
| Sampling and output | Logits, grammar, verifier, detokenizer and protocol renderer | Ties, stop conditions, token probabilities, stream fragments and final accounting |
| Multimodal and diffusion | Media processing, feature mapping, independent generation pipeline | Input order, cache identity, encoding, reproducible latent steps and quality |
| Infrastructure | Metrics, packaging, CI or external operator releases | Disabled instrumentation, build/runtime versions, optional dependencies and discovery |

Record who owns the state before and after each asynchronous handoff. Explain what happens if cancellation, a late result or a version change races with completion. For example, if a streamed request leaks after disconnect, first find where the abort stops propagating. Reuse the existing retirement path and verify exactly one release.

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

## Ascend-specific review

Follow the [backend map](repo-map.md) from the existing registry, factory or platform hook to the real consumer before adding a device check. Prefer one dispatch path and lazy dependencies. A method on a base class may not be used by a particular pool or runner.

For Python changes run `python3 "$SKILL/scripts/check_npu_patch.py" --base "$BASE"` in the target SGLang repository. Set `SKILL` to the installed skill directory and `BASE` to the comparison ref. This checks committed changes since the merge base. Pipe staged or working-tree diffs separately. Review every SYNC, BRANCH and IMPORT finding plus the SHARED file list. Inspect implicit scalar reads, variable shapes and async copy lifetimes in the actual path. The scanner cannot infer tensor placement or verify other languages. See the [review checklist](shared-code-review.md) and [host synchronization guide](host-sync.md).

## Evidence and review

- Run the smallest relevant existing suite, then cover enabled, disabled and fallback paths. Distinguish static analysis, CPU reference, emulation and hardware results. Include idle ranks, padding, repeated use and shape transitions when applicable.
- Use authorized resources only. Record the software stack, model revision, serving options and effective flags. Keep secrets, internal paths and raw data private. Avoid interfering with shared jobs.
- A smoke request verifies service behavior. Evaluate quality with the agreed dataset, actual generation parameters, valid sample count and raw report. Treat output matching separately from task accuracy.
- Keep workload, routing and cache preparation fixed. Compare baseline and candidate with identical flags before toggling one feature. Report per-seed throughput, latency distribution, errors and independent steady-state decode statistics. Profile separately, verify stage coverage, and count physical streams and device execution intervals.
- The optional [run audit](../scripts/audit_run.py) targets EvalScope GPQA Diamond or native SGLang GSP JSONL. The [graph audit](../scripts/audit_graph.py) expects repeated annotated Ascend prefill steps. A benchmark or model outside these formats needs its own acceptance criteria.
- Validate the final tree using the repository's hooks. Stage only the intended changes. Push and create or update a PR only when authorized. Verify the remote head and report untested cases, raw evidence locations and risks. Inspect the first CI failure before considering any retry.
