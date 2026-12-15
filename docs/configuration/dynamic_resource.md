# Resource & Placement Sizing

Different tasks may require different resource needs and this is considered in the design of distrops.
Example a preprocessing tasks may not require GPU but CPU of amounts different from other tasks. 

`distrops` isolates each pipeline stage inside its own Ray worker process with explicit CPU and GPU bounds while grouping all stages of a Hyperparameter Optimization (HPO) trial into a single **Ray Placement Group**. This prevents GPU out-of-memory (OOM) collisions, eliminates VRAM leaks between stages, and enables fractional GPU packing across concurrent trials.

---

## How Trial Budgets & Stage Resources Interact

In `distrops`, resource allocation operates at **two levels**:

1. **Trial Placement Group (`infrastructure.trial_cpu` / `infrastructure.trial_gpu`):** Reserves the total resource envelope for an entire trial on a single node (or across a placement bundle) before the trial starts.
2. **Stage Worker Allocation (`workflows[*].resources.cpu` / `gpu`):** Controls how much compute each individual stage claims while executing inside that trial.

~~~yaml
infrastructure:
  storage_path: "/mnt/shared/ray_results"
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
      output_dir: "/mnt/shared/processed_data"

  - name: "gradient_descent"
    _registry_: "tasks"
    resources:
      cpu: 2
      gpu: 0.5     # Claims the trial's 0.5 GPU slice during training
    params:
      train_data_path: "${stages.0.train_data_path}"
      test_data_path: "${stages.0.test_data_path}"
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

---

## Next Steps

* [**Build Your First Plugin**](../how_to/how_to_register_plugin.md) — Register custom PyTorch models, losses, and multi-stage tasks with `@registry.register`.
* [**Idempotent Distributed Workflow**](../concepts/idempotent_distributed_workflow.md) — Learn how `_DatasetPrepCoordinator` prevents duplicate dataset preprocessing across concurrent trials.