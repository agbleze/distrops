# System Architecture & Distributed Internals

This document details the internal runtime architecture, process boundaries, concurrency primitives, and storage lifecycle invariants of `distrops`. It is intended for core maintainers and contributors extending `src/distrops/`.

---

## 1. Repository Layout & Module Boundaries

`distrops` enforces strict separation between CLI entrypoints, static validation/resolution, orchestration planes, and stateless execution tasks:

```text
src/distrops/
├── driver/
│   └── cli.py                           # CLI parser (`distrops train`, `distrops hpo`)
├── orchestrator/
│   ├── train_orchestrator.py            # Single-run driver + TensorBoard SummaryWriter sync
│   ├── hpo_orchestrator.py              # Ray Tune Tuner setup, `_run_hpo_trial` trainable, live queue bridge
│   └── engine.py                        # `PipelineOrchestrator` & `_execute_isolated_stage` Ray remote task
├── validation/
│   └── dag_validator.py                 # `validate_pipeline_dag` static TypedDict & signature audit
├── utils/
│   ├── config_utils.py                  # Recursive `_target_`/`_partial_` resolver & `_search_space_` AST tools
│   └── uri_utils.py                     # Filesystem-agnostic PyArrow `FileSystem` helpers (local + S3/GCS)
├── plugin/
│   └── plugin.py                        # `load_plugins` + `cloudpickle.register_pickle_by_value`
├── registry/
│   └── registry.py                      # Namespace-isolated `Registry` singleton (`tasks`, `models`, etc.)
├── callbacks/
│   └── callback_utils.py                # `BestTrialOnlyCheckpointCallback` global Tune checkpoint pruner
└── task/
    ├── hugging_face_llm_data_preprocess.py # `HuggingFaceDataWorkflow` + `_DatasetPrepCoordinator` actor
    └── gradient_descent_task.py         # `GradientDescentTask` PyTorch training & validation loop
```

---

## 2. Distributed Execution Topology

`distrops` partitions execution across **three isolated planes** so control-plane scheduling, shared dataset preparation, and GPU-bound stage workers never contend for resources or leak memory:

```mermaid
flowchart TB
    subgraph Driver["Driver Process (CLI / Orchestrator)"]
        CLI["cli.py (train | hpo)"] --> VAL["validate_pipeline_dag()"]
        VAL --> CFG["extract_search_spaces() / resolve_config_targets()"]
    end

    subgraph TuneControl["Ray Tune Control Plane (HPO Mode)"]
        TUNER["tune.Tuner (OptunaSearch + ASHAScheduler)"]
        CB["BestTrialOnlyCheckpointCallback"]
        TUNER <--> CB
    end

    subgraph TrialPG["Per-Trial Placement Group (trial_cpu, trial_gpu)"]
        COORD["_run_hpo_trial Actor (1.0 CPU, 0.0 GPU)"]
        QUEUE[("RayQueue (IPC)")]
        STAGE0["_execute_isolated_stage: Stage 0 (CPU Worker)"]
        STAGE1["_execute_isolated_stage: Stage 1 (GPU Worker)"]

        COORD -- "1. .remote()" --> STAGE0
        STAGE0 -- "DataPrepOutput" --> COORD
        COORD -- "2. .remote()" --> STAGE1
        STAGE1 -- "per-epoch metrics" --> QUEUE
        QUEUE -- "tune.report()" --> COORD
    end

    subgraph ClusterSingleton["Cluster-Wide Detached Singleton"]
        PREP["_DatasetPrepCoordinator (MD5 Named Actor)"]
    end

    CFG --> TUNER
    TUNER --> COORD
    STAGE0 <-->|"Lock & Cache Check"| PREP
    COORD -->|"metrics + checkpoint"| TUNER
```

---

## 3. Process Isolation & Placement Group Mechanics

### Per-Trial Coordinator (`_run_hpo_trial`)
In `src/distrops/orchestrator/hpo_orchestrator.py`, `tune.with_resources` wraps `_run_hpo_trial` inside a `PlacementGroupFactory` requesting `[{"CPU": trial_cpu, "GPU": trial_gpu}]` while restricting the coordinator trainable itself to `{"CPU": 1, "GPU": 0}`.

* **Why `0.0 GPU` on Coordinator:** Keeps the entire `trial_gpu` budget available for child stage tasks spawned inside that trial's Placement Group without deadlocking or fragmenting CUDA contexts.

### Stateless Stage Workers (`_execute_isolated_stage`)
In `src/distrops/orchestrator/engine.py`, `PipelineOrchestrator.run()` dispatches every stage as a stateless `@ray.remote` function (`_execute_isolated_stage.options(num_cpus=..., num_gpus=...).remote(...)`):

1. **Worker Hydration:** Calls `load_plugins()` and `resolve_config_targets()` inside the worker process so `nn.Module` weights and optimizers are instantiated directly on the target node rather than pickled over the network.

2. **Signature Filtering:** Inspects `workflow_instance.__call__` via `inspect.signature` and passes only matching keys from `execution_context` (unless `**kwargs` is accepted).

3. **CUDA & Host Memory Release:** When `_execute_isolated_stage` exits, Ray reclaims the worker's CUDA context and host RAM before the next stage begins.

---

## 4. Cluster-Wide Idempotent Data Synchronization (`_DatasetPrepCoordinator`)

In `src/distrops/task/hugging_face_llm_data_preprocess.py`, concurrent HPO trials share Stage 0 preprocessing without race conditions via a **named detached Ray actor**:

1. **Deterministic Actor Naming:** `normalize_uri(output_dir)` and `max_samples` are hashed (`MD5[:12]`) to construct `actor_name = f"prep_coordinator_{dir_hash}"`.
2. **Atomic Get-or-Create:** `HuggingFaceDataWorkflow` instantiates `_DatasetPrepCoordinator.options(name=actor_name, get_if_exists=True, lifetime="detached").remote(...)`.
3. **Single-Writer Serialization:** Inside `_DatasetPrepCoordinator.prepare(...)`:
   * Checks `uri_exists(train_path)` and `uri_exists(test_path)` via `pyarrow.fs.FileSystem`. On a cache hit, returns paths immediately.
   * On a cache miss, tokenizes splits to unique temporary files (`*.<uuid>.tmp`) and promotes them atomically via `move_uri(...)` (`FileSystem.move`), preventing concurrent readers from observing partial Parquet files.

---

## 5. Live Metric IPC (`RayQueue`) & TensorBoard Parity

`PipelineOrchestrator.run()` accepts optional `metrics_queue` and `report_fn` hooks:
* **Inside `GradientDescentTask`:** At the end of each epoch, the worker pushes `{"training_iteration", "eval_loss", "eval_accuracy", "checkpoint_point"}` onto `metrics_queue`.
* **Polling Loop (`engine.py`):** While awaiting `ray.wait([stage_ref], timeout=0.5)`, the orchestrator drains `metrics_queue` and invokes `report_fn(payload)`:
  * **In `distrops hpo` (`hpo_orchestrator.py`):** `report_fn` packages `checkpoint_point` via `Checkpoint.from_directory(...)` and calls `tune.report(metrics, checkpoint=tune_ckpt)`, feeding live metrics to `ASHAScheduler` mid-run.
  * **In `distrops train` (`train_orchestrator.py`):** `report_fn` writes scalars to `tensorboardX.SummaryWriter` and syncs event files to `storage_path` via `pyarrow.fs.FileSystem` (supporting both local disk and `s3://`/`gs://`).

---

## 6. Two-Tier Checkpoint Lifecycle & Storage Hygiene

All path operations route through `src/distrops/utils/uri_utils.py` (`normalize_uri`, `join_uri`, `uri_exists`, `move_uri`, `save_torch_state_dict`, `delete_uri_dir`) backed by `pyarrow.fs.FileSystem.from_uri(...)`:

1. **Tier 1 — Ephemeral Staging Cleanup (`delete_uri_dir`):**
   * During `distrops hpo`, `PipelineOrchestrator` defaults `checkpoint_dir` to `<storage_path>/<experiment_name>/.staging_checkpoints`.
   * Immediately after `tune.report(..., checkpoint=tune_ckpt)` copies `<staging>/_<run_id>` into Ray Tune's trial directory, `_report_live_with_checkpoint` (and the `finally:` block in `_run_hpo_trial`) calls `delete_uri_dir(ckpt_dir, prune_empty_parent=True)` to remove `_<run_id>` and prune `.staging_checkpoints` once empty.
2. **Tier 2 — Global Sweep Pruning (`BestTrialOnlyCheckpointCallback`):**
   * In `src/distrops/callbacks/callback_utils.py`, `on_trial_complete` compares finite `metric` scores (breaking ties deterministically by `trial_id`).
   * Whenever a new global best trial completes, the previous best trial's checkpoint directory is removed via `ckpt.filesystem.delete_dir(ckpt.path)`; suboptimal or ASHA-pruned trials have their checkpoints deleted immediately upon completion.
