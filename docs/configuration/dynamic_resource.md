# Resource & Placement Sizing

Different tasks may require different resource needs and this is considered in the design of distrops.
Example a preprocessing tasks may not require GPU but CPU of amounts different from other tasks. 

`distrops` enforces **explicit compute and storage boundaries** and isolates each pipeline stage inside its own Ray worker process with explicit CPU and GPU bounds while grouping all stages of a Hyperparameter Optimization (HPO) trial into a single **Ray Placement Group**. This prevents GPU out-of-memory (OOM) collisions, eliminates VRAM leaks between stages, enables fractional GPU packing across concurrent trials and keeps disk/object storage strictly bounded.


---

## How Trial Budgets & Stage Resources Interact

In `distrops`, resource allocation operates at **two levels**:

1. **Trial Placement Group (`infrastructure.trial_cpu` / `infrastructure.trial_gpu`):** Reserves the total resource envelope for an entire trial on a single node (or across a placement bundle) before the trial starts.
2. **Stage Worker Allocation (`workflows[*].resources.cpu` / `gpu`):** Dynamically controls how much compute each individual stage claims while executing inside that trial and release immediately upon completion.


~~~yaml
infrastructure:
  storage_path: "/tmp/shared/ray_results"
  experiment_name: "fractional_gpu_sweep"
  trial_cpu: 4
  trial_gpu: 0.5   # Reserves 50% of one GPU per concurrent trial

workflows:
  - name: "prepare_huggingface_data"
    _registry_: "tasks"
    resources:
      cpu: 4       # Uses CPU cores only; leaves GPU free
      gpu: 0.0
    params:
      dataset_name: "legacy-datasets/banking77"
      pretrained_model_name_or_path: "microsoft/deberta-v3-small"
      output_dir: "/tmp/shared/processed_data"

  - name: "gradient_descent"
    _registry_: "tasks"
    resources:
      cpu: 2
      gpu: 0.5     # Claims the trial's 0.5 GPU slice during training
    params:
      train_data_path: "/tmp/shared/processed_data/train_data_path.parquet"
      test_data_path: "/tmp/shared/processed_data/test_data_path.parquet"
      epochs: 3
~~~

!!! info
    The resources key in config file is used to specify the resource amount to provision for that task

---

## Sizing Guidelines

| Workload Scenario | `trial_cpu` | `trial_gpu` | Stage `resources` | Result |
| :--- | :--- | :--- | :--- | :--- |
| **CPU-Only / Classical ML** | `2` – `4` | `0.0` | `cpu: 2, gpu: 0.0` | Packs multiple trials onto multi-core CPU nodes with zero GPU contention. |
| **Small Transformers / Tabular DL (2 trials per GPU)** | `4` | `0.5` | Data: `cpu: 4, gpu: 0.0`<br>Train: `cpu: 2, gpu: 0.5` | Runs **2 concurrent HPO trials on 1 physical GPU** (e.g., 2× on a 24 GB RTX 4090 or A10G). |
| **Large Models / Full GPU per Trial** | `8` | `1.0` | Data: `cpu: 8, gpu: 0.0`<br>Train: `cpu: 4, gpu: 1.0` | Dedicates **1 full physical GPU** per trial while keeping data preprocessing CPU-only. |

---

## Process Isolation & Memory Hygiene

* **Zero VRAM Leakage Between Stages:** Because each stage runs in a stateless `@ray.remote` worker task (`_execute_isolated_stage`), CUDA contexts and intermediate tensors are released cleanly when a stage finishes.
* **Zero-GPU Trial Coordinator (`_run_hpo_trial`):** The per-trial coordinator actor requests `0.0 GPU`, ensuring coordinator orchestration never blocks GPU workers.
* **Preventing Placement Group Deadlocks:** Always ensure every stage's `resources.cpu` and `resources.gpu` are **less than or equal to** `infrastructure.trial_cpu` and `infrastructure.trial_gpu` (and within the physical capacity of a single cluster node).
* **Global Storage Bounding** `hpo_bounds.keep_best_trial_only` Prunes suboptimal and early-stopped trial checkpoints globally across all live trials during distributed HPO, retaining **only a single global best checkpoint** on local or cloud storage (`s3://`, `gs://`).

---

## Global Storage Resource Management (`keep_best_trial_only`)

Large neural network checkpoints (`best_model.pt`) quickly exhaust local NVMe disks or cloud storage quotas during multi-trial sweeps. When `hpo_bounds.keep_best_trial_only: true` (default):

* **Global Best Retention:** Across all live and completed trials in a distributed sweep, `distrops` tracks the global best `metric` (`min` or `max`) and immediately deletes `checkpoint_*` directories of suboptimal or early-stopped trials upon completion.
* **Ephemeral Staging Cleanup:** Per-trial staging directories (`.staging_checkpoints/_<run_id>`) are removed immediately after transferring ownership to tuning library (Example, Ray Tune)—leaving **at most one global best checkpoint** persisted at sweep completion while keeping lightweight scalar logs (`progress.csv`, `params.json`, TensorBoard `events*`) intact for every trial.
* **Storage-Agnostic Execution:** Pruning operates uniformly across local filesystems and remote object stores (`s3://`, `gs://`).

---

### Critical Scheduling Rules

1. **Stage Bounds Must Fit Inside Trial Bounds:** Every stage's `resources.cpu` and `resources.gpu` must be **less than or equal to** `infrastructure.trial_cpu` and `infrastructure.trial_gpu` (and within a single cluster node's physical capacity), or Ray will stall waiting for an unfulfillable resource bundle.
2. **Isolate CPU Preprocessing from GPU Training:** Always assign `gpu: 0.0` to data preprocessing stages (`prepare_huggingface_data`) so tokenization workers never claim GPU slices or initialize CUDA contexts.
3. **VRAM Budget Margin:** When packing `N` trials onto a single GPU (`trial_gpu: 1 / N`), ensure peak per-trial VRAM (`model + optimizer states + activations`) stays below `85%` of `(total_gpu_vram / N)` to account for PyTorch's caching allocator.


## Next Steps

* [**Build Your First Plugin**](../how_to/how_to_register_plugin.md) — Register custom PyTorch models, losses, and multi-stage tasks with `@registry.register`.
* [**Idempotent Distributed Workflow**](../concepts/idempotent_distributed_workflow.md) — Learn how `_DatasetPrepCoordinator` prevents duplicate dataset preprocessing across concurrent trials.