# Configuration Reference

`distrops` uses a **declarative YAML configuration architecture** so researchers and ML engineers can define complete multi-stage workflows, hardware boundaries, and cross-stage hyperparameter sweeps without writing orchestration boilerplate.

---

## Why Declarative Configuration?

In traditional ML pipelines, changing an optimizer, swapping a loss function, or turning a single training script into a distributed Ray Tune sweep requires editing orchestration code. `distrops` decouples **what runs** (your pure PyTorch, Hugging Face, or custom Python modules) from **how it is orchestrated** (resource allocation, stage piping, checkpoint pruning, and hyperparameter sampling):

* **Reproducibility:** Every `distrops train` or `distrops hpo` run is driven by a single version-controllable YAML manifest.
* **Compile-Time Safety:** Before allocating GPUs, `validate_pipeline_dag()` audits all `_target_` import paths, `_partial_` signatures, and stage-to-stage Input-Output contracts.
* **Seamless `train` → `hpo` Promotion:** Switching from a single baseline run (`distrops train`) to a distributed sweep (`distrops hpo`) requires only adding an `hpo_bounds` block and marking tunable parameters with `_search_space_: true`.

---

## Top-Level Manifest Structure

A `distrops` configuration file consists of four top-level sections:

```yaml
plugins:        # Optional: Python file paths or module to plug into the workflow
infrastructure: # Required: Storage paths, experiment naming, and trial resource budgets
hpo_bounds:     # Required for `distrops hpo` only: Search algorithm, scheduler, and trial count
workflows:      # Required: Ordered list of tasks for execution stages (DAG)
```

---

## 1. `plugins` (Optional)

A list of your own external Python file paths or importable module dot-paths. Your callable objects in the file maybe be 
registered into distrops registry with `@registry.register(...)` definitions or left as plain python object. `distrops` loads these modules on both the driver and remote Ray workers for distributed execution before validating or running the pipeline.

```yaml
plugins:
  - "/mnt/shared/my_project/custom_losses.py"
  - "my_package.models.resnet_plugin"
```

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `plugins` | `list[str]` | `[]` | File paths (`.py`) or module dot-paths you include for use. |

---

## 2. `infrastructure`

Defines experiment storage locations (local paths or cloud URIs such as `s3://` and `gs://`) and per-trial Ray Placement Group resource budgets.

```yaml
infrastructure:
  storage_path: "/mnt/shared/ray_results"
  experiment_name: "deberta_banking77_sweep"
  trial_cpu: 4
  trial_gpu: 0.5
```

| Key | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `storage_path` | `str` | No | `"./ray_results"` | Root directory or cloud URI (`s3://...`, `gs://...`) for TensorBoard logs, trial metadata, and checkpoints. Relative local paths are automatically resolved to absolute paths on the driver. |
| `experiment_name` | `str` | No | `"distrops_experiment"` | Subdirectory name inside `storage_path` grouping all runs/trials for the experiment. |
| `trial_cpu` | `int \| float` | No | `1` | Total CPU cores reserved per concurrent HPO trial Placement Group. |
| `trial_gpu` | `float` | No | `0.0` | Total GPU allocation per concurrent HPO trial (supports fractional values like `0.25` or `0.5` for multi-trial GPU packing). |

---

## 3. `hpo_bounds` (`distrops hpo` Only)

Configures Hyperparameter Optimization sweep and automated checkpoint pruning. You are allowed to choose any framework or 
even introduce your own search algorithm for selecting hyperparameter optimization. By default, Ray Tune which provides an 
interface to several frameworks is used to define search algorithm, early-stopping scheduler and trial budget among others.

!!! note "`hpo_bounds` set optimization guide/boundary"

!!! warning "Single-Run `distrops train` Enforcement"
    `distrops train` requires concrete parameter values and rejects configs containing `_search_space_: true` with a `PipelineValidationError`. Remove `_search_space_` blocks (or maintain separate `train.yml` and `hpo.yml` files) for deterministic single runs.

```yaml
hpo_bounds:
  metric: "eval_loss"
  mode: "min"
  num_samples: 12
  max_concurrent_trials: 4
  keep_best_trial_only: true

  search_alg:
    _target_: "ray.tune.search.optuna.OptunaSearch"
    metric: "eval_loss"
    mode: "min"

  scheduler:
    _target_: "ray.tune.schedulers.ASHAScheduler"
    time_attr: "training_iteration"
    max_t: 5
    grace_period: 1
    reduction_factor: 2
```

| Key | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `metric` | `str` | Yes | — | Name of the scalar metric reported by the task (e.g., `"eval_loss"`, `"eval_accuracy"`). |
| `mode` | `"min" \| "max"` | Yes | `"min"` | Optimization direction (`"min"` to minimize loss, `"max"` to maximize accuracy/F1). |
| `num_samples` | `int` | Yes | `1` | Total number of hyperparameter trials to sample and evaluate. |
| `max_concurrent_trials` | `int \| None` | No | `None` | Optional cap on concurrent active trials (defaults to cluster resource capacity). |
| `keep_best_trial_only` | `bool` | No | `true` | When `true`, deletes `checkpoint_*` directories of pruned or suboptimal trials immediately upon completion, retaining only the single global best checkpoint while preserving TensorBoard metrics across all trials. |
| `search_alg` | `dict` | No | Random/Grid | Recursive `_target_` definition for a Ray Tune `Searcher` (e.g., `OptunaSearch`, `HyperOptSearch`). |
| `scheduler` | `dict` | No | `FIFOScheduler` | Recursive `_target_` definition for a Ray Tune `TrialScheduler` (e.g., `ASHAScheduler`, `PopulationBasedTraining`). |

---

## 4. `workflows`

An ordered list of execution stages. Stages run sequentially within a trial, passing typed output dictionaries (`TypedDict`) downstream via `${stages.<index>.<key>}` references.

```yaml
workflows:
  - name: "prepare_huggingface_data"
    _registry_: "tasks"
    resources:
      cpu: 4
      gpu: 0.0
    params:
      dataset_name: "PolyAI/banking77"
      pretrained_model_name_or_path: "microsoft/deberta-v3-small"
      output_dir: "/mnt/shared/processed_data"

  - name: "gradient_descent"
    _registry_: "tasks"
    resources:
      cpu: 2
      gpu: 0.5
    params:
      train_data_path: "\${stages.0.train_data_path}"
      test_data_path: "\${stages.0.test_data_path}"
      epochs: 3
      batch_size: 16
      model:
        _target_: "transformers.AutoModelForSequenceClassification.from_pretrained"
        pretrained_model_name_or_path: "microsoft/deberta-v3-small"
        num_labels: 77
      optimizer:
        _target_: "torch.optim.AdamW"
        _partial_: true
        lr: 3.0e-5
```

| Key | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `name` | `str` | Yes | — | Registered name of the task/workflow (e.g., `"gradient_descent"`) or a valid Python import dot-path. |
| `_registry_` | `str` | No | `"workflows"` | Registry namespace to resolve `name` from (typically `"tasks"` or `"workflows"`). |
| `resources` | `dict` | No | `{"cpu": 1, "gpu": 0.0}` | Ray worker resource allocation (`cpu`, `gpu`) for this isolated stage process. |
| `params` | `dict` | Yes | `{}` | Keyword arguments passed to the task's `__call__` method. Supports nested `_target_`, `_partial_`, `_search_space_`, and `${stages.*}` references. |

---

## Next Steps

* [**Declaring Entities & Meta-Keys**](declaring_entities.md) — Learn how to declare `_target_` objects, `_partial_` factories, `_search_space_` distributions, and cross-stage `${stages.*}` wiring.
* [**Resource & Placement Sizing**](dynamic_resource.md) — Understand how `trial_cpu`/`trial_gpu` budgets interact with per-stage `resources`.