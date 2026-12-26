# Pre-Flight DAG & Configuration Validation

In distributed ML clusters, configuration errors—such as a typo in an import dot-path, a missing required parameter in Stage 2, or an un-sampled hyperparameter distribution—often surface only **after** expensive GPU clusters have been provisioned and upstream preprocessing stages have run for minutes or hours.

`distrops` eliminates wasted cluster time by validating the configuration before even starting actual workflow orchestration. It runs **compile-time static validation pass** on the driver node before initializing Ray workers or claiming GPUs.

---

```mermaid
flowchart TB
    YAML["CLI Invocation\ndistrops train | distrops hpo"]:::storage

    subgraph Preflight["Driver Pre-Flight Gate (0 GPUs)"]
        direction TB
        P1["1. Mode & Search-Space Guardrails\nCheck _search_space_ vs. hpo_bounds"]:::control
        P2["2. Symbol & Registry Resolution\nVerify _registry_ & importlib dot-paths"]:::worker
        P3["3. Signature & Factory Audit\nInspect __init__ & _partial_ kwargs"]:::worker
        P4["4. TypedDict Graph Simulation\nStage 0 (DataPrepOutput) -> Stage 1 (gradient_descent)"]:::control
        PASS{"All Checks\nPass?"}:::control

        P1 --> P2 --> P3 --> P4 --> PASS
    end

    FAIL["Abort Immediately\nPipelineValidationError / KeyError"]:::actor
    RAY["Provision Ray Cluster & GPUs\nDispatch Isolated Stage Workers"]:::worker

    YAML --> P1
    PASS -->|"No"| FAIL
    PASS -->|"Yes"| RAY
```


## Validation Lifecycle & Failure Guarantees

When you invoke `distrops train` or `distrops hpo`, the framework executes four static checks in sequence before dispatching any remote tasks:

| Validation Phase | What Is Audited | Failure Mode |
| :--- | :--- | :--- |
| **1. Mode & Search Space Guardrails** | Verifies whether `_search_space_: true` nodes exist in the configuration tree and validates that they match the active CLI command (`train` vs. `hpo`). | Raises `PipelineValidationError` with the exact dot-path (e.g., `workflows.1.params.optimizer.lr`) if `_search_space_` appears in `distrops train`, or if `hpo_bounds` is missing in `distrops hpo`. |
| **2. Symbol & Registry Resolution** | Confirms every stage `name` and nested `_target_` resolves to a valid registered component in `_registry_` or an importable Python callable/class. | Fails immediately with `KeyError` or `ImportError` before worker allocation. |
| **3. Constructor & Factory Signature Audit** | Inspects `__init__` or function signatures for every `_target_` and `_partial_: true` node to ensure required arguments are bound and no unexpected keyword arguments exist. | Catches misspelled hyperparameters (e.g., `learn_rate` instead of `lr`) prior to execution. |
| **4. Multi-Stage `TypedDict` Graph Simulation** | Walks `workflows:` from Stage `0` to `N`, simulating `pipeline_state` propagation across stages using each task's `TypedDict` return annotation. | Raises `PipelineValidationError` listing any missing required parameter not satisfied by YAML `params:` or upstream stage outputs. |

---

## How Multi-Stage `TypedDict` Graph Simulation Works

Rather than executing stage logic during validation, `distrops` performs static dataflow analysis over stage signatures:

1. **Initial State:** Seeds simulated `pipeline_state` with top-level manifest keys (`infrastructure`, `workflows`, etc.).
2. **Stage Input Check:** For each stage `idx`, collects all explicit keys in `workflows[idx].params` plus simulated `pipeline_state`. Every parameter in the task's `__call__` signature **without a default value** (excluding runtime-injected hooks like `metrics_queue`) must exist in that combined set.
3. **Output State Promotion:** Reads the `TypedDict` return annotation on `__call__` (such as `DataPrepOutput` emitting `train_data_path` and `test_data_path`) and adds its declared keys into simulated `pipeline_state` for downstream stages (`idx + 1 .. N`).

!!!example " Example: Catching a Broken Stage Contract Before Execution"

    If Stage 0 (`prepare_huggingface_data`) emits `train_data_path` and `test_data_path`, and Stage 1 (`gradient_descent`) requires both:

    ```yaml
        workflows:
        - name: "prepare_huggingface_data"
            _registry_: "tasks"
            params:
            dataset_name: "legacy-datasets/banking77"
            output_dir: "/mnt/shared/processed"

        - name: "gradient_descent"
            _registry_: "tasks"
            params:
            epochs: 3
            # train_data_path & test_data_path omitted -> satisfied by Stage 0's DataPrepOutput
    ```

    If Stage 0 is removed or replaced with a custom task whose `TypedDict` omits `test_data_path`, pre-flight validation aborts immediately with:

        PipelineValidationError: Stage 1 ('gradient_descent') is missing required parameter(s): ['test_data_path']

---

## Mode Isolation: `distrops train` vs. `distrops hpo`

`distrops` enforces strict semantic separation between deterministic single-run execution and stochastic hyperparameter sweeps:

* **`distrops train` (Deterministic Execution):** Requires a fully concrete configuration tree. If any leaf dictionary contains `_search_space_: true`, validation fails fast rather than, for example, passing an un-sampled Ray Tune distribution object (`Float`, `Categorical`) into a PyTorch optimizer or data loader.

* **`distrops hpo` (Stochastic Sweep Execution):** Requires a valid `hpo_bounds` block (`metric`, `mode`, `num_samples`) and extracts every `_search_space_: true` node into Ray Tune's `param_space` before validating each sampled trial configuration.

---

## Related Concepts

* [**Defining Stage Interface Contracts**](../how_to/define_interface_contracts.md) — How to annotate custom tasks with `TypedDict` return types.
* [**Idempotent Distributed Workflows**](idempotent_distributed_workflow.md) — How `distrops` isolates stage workers and synchronizes shared datasets at runtime.
