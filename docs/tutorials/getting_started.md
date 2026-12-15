# Getting Started

This guide walks you through installing **`distrops`**, creating a tiny synthetic dataset, running a deterministic baseline training pipeline, and scaling it into an asynchronous hyperparameter optimization (HPO) sweep—all on a standard CPU.

---

## Prerequisites

* **Python:** `3.10` or newer
* **Operating System:** Linux, macOS, or Windows (WSL2 recommended for Ray multi-worker execution)

---

## 1. Install `distrops`

Install **`distrops`** from PyPI inside a clean virtual environment:

=== "pip"

    ```bash
    pip install distrops
    ```

=== "Poetry"

    ```bash
    poetry add distrops
    ```

*(Optional) To include TensorBoard for live scalar metric visualization:*

```bash
pip install "distrops[dashboard]"
```

Verify the CLI entrypoint is available:

```bash
distrops --help
```

---

## 2. Create a Minimal Synthetic Dataset

Create a temporary workspace (`quickstart_demo/`) with a tiny 2-class Parquet dataset so you can test the execution engine immediately without downloading large external data:

```bash
mkdir -p /tmp/quickstart_demo/data
python -c '
import pandas as pd

df = pd.DataFrame({
    "x": [[0.1, 0.2, 0.3, 0.4], [0.9, 0.8, 0.7, 0.6]] * 16,
    "y": [0, 1] * 16,
})
df.to_parquet("/tmp/quickstart_demo/data/train.parquet")
df.head(8).to_parquet("/tmp/quickstart_demo/data/test.parquet")
print("Saved train.parquet and test.parquet")
'
```

---

## 3. Train a model using a Deterministic Baseline

distrops uses `train` terminal subcommand to run a training workflow which can be dynamically composed. For this quickstart, test the package with a gradient_descent training task.

`distrops train` executes your multi-stage DAG once using **concrete, fixed hyperparameters**.

The complete workflow execution is run using a configuration file and a sample for this exercise
is provided as follows.

Create **`quickstart_demo/train.yml`**:
!!! tip "Local & Cloud Paths in Ray"
    Because Ray executes tasks inside isolated worker sessions, always specify **absolute paths** (e.g., `/mnt/shared/data/...` or `/tmp/...`) or **cloud URIs** (`s3://...`, `gs://...`) for dataset parameters rather than relative paths (`./data`).

```yaml
infrastructure:
  storage_path: "/tmp/quickstart_demo/ray_results"
  experiment_name: "hello_distrops_train"
  trial_cpu: 2
  trial_gpu: 0.0

workflows:
  - name: "gradient_descent"
    _registry_: "tasks"
    resources:
      cpu: 2
      gpu: 0.0
    params:
      train_data_path: "/tmp/quickstart_demo/data/train.parquet"
      test_data_path: "/tmp/quickstart_demo/data/test.parquet"
      checkpoint_dir: "/tmp/quickstart_demo/checkpoints"
      epochs: 3
      batch_size: 8
      model:
        _target_: "torch.nn.Linear"
        in_features: 4
        out_features: 2
      optimizer:
        _target_: "torch.optim.AdamW"
        _partial_: true
        lr: 0.01
      loss:
        _target_: "torch.nn.CrossEntropyLoss"
```

Execute the single training run:

```bash
distrops train --config_path quickstart_demo/train.yml
```

### What Happens Under the Hood

1. **Preflight Validation:** `distrops` verifies that `gradient_descent` exists in the `tasks` registry, checks that no un-sampled `_search_space_` blocks are present, and validates every `_target_` import and constructor signature *before* spinning up Ray workers.

2. **Isolated Execution:** Ray dispatches `GradientDescentTask` onto a dedicated worker with `2 CPU` and `0.0 GPU`, streams Parquet batches via `ray.data`, trains the `torch.nn.Linear` classifier for 3 epochs, and saves `best_model.pt`.

---

## 4. Scale to Distributed HPO (`distrops hpo`)

To turn that exact same pipeline into a distributed hyperparameter search, add an **`hpo_bounds:`** block and mark any parameter you want to tune with **`_search_space_: true`**.

Create **`quickstart_demo/hpo.yml`**:

```yaml
infrastructure:
  storage_path: "/tmp/quickstart_demo/ray_results"
  experiment_name: "hello_distrops_hpo"
  trial_cpu: 2
  trial_gpu: 0.0

hpo_bounds:
  metric: "eval_loss"
  mode: "min"
  num_samples: 4
  keep_best_trial_only: true

  search_alg:
    _target_: "ray.tune.search.optuna.OptunaSearch"
    metric: "eval_loss"
    mode: "min"

  scheduler:
    _target_: "ray.tune.schedulers.ASHAScheduler"
    time_attr: "training_iteration"
    max_t: 3
    grace_period: 1
    reduction_factor: 2

workflows:
  - name: "gradient_descent"
    _registry_: "tasks"
    resources:
      cpu: 2
      gpu: 0.0
    params:
      train_data_path: "/tmp/quickstart_demo/data/train.parquet"
      test_data_path: "/tmp/quickstart_demo/data/test.parquet"
      checkpoint_dir: "/tmp/quickstart_demo/checkpoints"
      epochs: 3
      batch_size:
        _target_: "ray.tune.choice"
        _search_space_: true
        categories: [4, 8, 16]
      model:
        _target_: "torch.nn.Linear"
        in_features: 4
        out_features: 2
      optimizer:
        _target_: "torch.optim.AdamW"
        _partial_: true
        lr:
          _target_: "ray.tune.loguniform"
          _search_space_: true
          lower: 0.001
          upper: 0.1
      loss:
        _target_: "torch.nn.CrossEntropyLoss"
```

Launch the distributed sweep:

```bash
distrops hpo --config_path quickstart_demo/hpo.yml
```

### Key Features Demonstrated
* **Cross-Stage Search Spaces:** Optuna simultaneously tunes `batch_size` (task parameter) and `lr` (nested inside the `_partial_` `AdamW` factory).
* **Live Early Stopping (`ASHA`):** Weak trials are pruned after Epoch 1 (`grace_period: 1`), freeing worker slots immediately.
* **Automatic Storage Hygiene (`keep_best_trial_only: true`):** Suboptimal trial checkpoints are deleted on disk as soon as trials finish, leaving only the single global best checkpoint.

---

### Where Your Saved Checkpoints Live (`train` vs. `hpo`)

`distrops` automatically manages checkpoint paths based on whether you are running a single deterministic baseline (`distrops train`) or a distributed sweep (`distrops hpo`):

| Execution Mode | Final Checkpoint Location | Storage & Cleanup Behavior |
| :--- | :--- | :--- |
| **`distrops train`** | `<storage_path>/<experiment_name>/checkpoints/_<run_id>/best_model.pt` | **Kept permanently.** Overwrites `best_model.pt` in-place whenever validation loss improves, leaving **1 final model file**. |
| **`distrops hpo`** | `<storage_path>/<experiment_name>/_run_hpo_trial_.../checkpoint_00000x/best_model.pt` | The temporary `checkpoints/` staging folder is cleaned up automatically. When `keep_best_trial_only: true`, only **1 global best** trial checkpoint is retained in `storage_path`. |

!!! tip "Loading Your Trained Weights"
    After `distrops hpo` completes, check the **`Best Checkpoint Path`** line printed in your terminal output to load the winning `best_model.pt` directly with `torch.load(...)`.


## 5. Monitor Metrics Live in TensorBoard (Optional)

If you installed `distrops[dashboard]`, launch TensorBoard against your `storage_path` to inspect learning curves across all trials:

```bash
tensorboard --logdir /tmp/quickstart_demo/ray_results --host 0.0.0.0 --port 6006
```

---

## Next Steps

Now that your environment is verified, explore the core workflows and extension points:

* [**Build Your First Plugin**](../how_to/how_to_register_plugin.md) — Register custom PyTorch models, loss functions, and multi-stage tasks with `@registry.register`.
* [**Configuration Reference**](../configuration/config_schema_and_reference.md) — Deep dive into `_target_`, `_partial_`, `_search_space_`, and fractional GPU placement.
* [**Train DeBERTa with distrops**](../tutorials/train_deberta.md) — Run an end-to-end Hugging Face NLP preprocessing and fine-tuning pipeline.