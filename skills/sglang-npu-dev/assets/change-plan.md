# SGLang change proposal and review

Copy the relevant sections into the target repository's issue or PR template. Remove unused rows. Link a fixed revision and sanitized evidence.

## Behavior and scope

- What input or deployment exposes the need? What happens today? What should happen?
- Which default behavior, models and backends must stay unchanged?
- Which observation would invalidate the proposed solution?

## Existing design and reuse

Trace the public entry point to the actual producer, resource owner, device consumer and downstream reader. Include the feature-off path. For each proposed abstraction, try the existing framework first.

| Existing extension point | Input that exposes a gap | First violated contract and source location | Reuse, adapt, or leave unchanged |
| --- | --- | --- | --- |
| | | | |

## Boundaries and failure paths

- Which clients, processes, ranks, devices or storage systems exchange this data? Which versions can coexist?
- Who creates, updates and releases each new state? What remains valid after reordering, retry, cancellation or reload?
- Where is the commit point? How are partial results, late messages and rollback handled?

## Ownership and patch map

| Module and function | Responsibility and lifetime | Required change | Why here | Protected callers and fallback |
| --- | --- | --- | --- | --- |
| | | | | |

- Compare the best design without shared changes to the smallest shared extension. Justify each new parameter, override or platform check.
- What can be deleted? What will the next backend or format need to change?
- After implementation, explain any change in scope and repeat the reuse check against the final diff.

## Validation

| Case and invariant | Baseline / candidate SHA | Input, flags, hardware and versions | Observed result and evidence | Limits |
| --- | --- | --- | --- | --- |
| Default and feature off | | | | |
| Enabled and boundary cases | | | | |
| Relevant fallback or other backend | | | | |

Record commands, raw logs, error counts and untested paths. For performance, separate unprofiled measurements from trace analysis. For output differences, give the first differing position, reproduction status and remaining uncertainty.

## Platform review, if applicable

| Shared path or finding | Caller and affected backends | Why existing dispatch or a CPU mirror cannot cover it | Evidence or action |
| --- | --- | --- | --- |
| | | | |

Check optional imports, host waits, feature selection and fallback. Record why retained findings are safe. Separate code introduced here from existing issues.

## Delivery

List checks run on the final tree, review responses, known risks and rollback strategy. Confirm the target base, fork, branch, pushed SHA and PR URL before reporting completion.
