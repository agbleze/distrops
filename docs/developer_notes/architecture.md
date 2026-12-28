# System Architecture & Distributed Internals

This document details the internal runtime architecture, process boundaries, concurrency primitives, and storage lifecycle invariants of `distrops`. It is intended for core maintainers and contributors extending `src/distrops/`.

---


## 1. Architectural Layer & Module Boundaries

`distrops` enforces strict separation and one-way dependency boundaries between CLI entrypoints, static compile-time validation and resolution, distributed orchestration planes, and stateless execution tasks:

| Layer (`src/distrops/*`) | Core Responsibility | Isolation & Dependency Invariant |
| :--- | :--- | :--- |
| **`driver/`** | CLI parsing (`distrops train`, `distrops hpo`) and manifest loading. | Thin entrypoint only; delegates immediately to validation and orchestration. |
| **`validation/` & `utils/`** | Static `TypedDict` DAG auditing, AST `_search_space_` extraction, recursive `_target_`/`_partial_` resolution, and PyArrow URI I/O. | Pure static analysis and stateless helpers; never claims Ray GPUs or executes model code. |
| **`plugin/` & `registry/`** | Dynamic module/file hydration (`cloudpickle` by value) and namespace-isolated symbol lookup (`tasks`, `workflows`, `models`, `data_loaders`). | Runs identically on both the driver and remote workers to guarantee consistent symbol resolution. |
| **`orchestrator/`** | Driver runners (`train_orchestrator`, `hpo_orchestrator`), `PipelineOrchestrator`, Ray Placement Group sizing, and live `RayQueue` IPC polling. | Coordinates execution and telemetry; holds `0.0 GPU` on trial coordinators to prevent CUDA contention. |
| **`task/` & `callbacks/`** | Built-in stage callables (`HuggingFaceDataWorkflow`, `GradientDescentTask`), detached data-prep synchronization, and global checkpoint pruning. | Stateless stage workers (`__call__(...) -> TypedDict`) with zero coupling to CLI or Ray Tune setup. |

---


## 2. Distributed Execution Topology

`distrops` partitions execution across **three isolated planes** so control-plane scheduling, shared dataset preparation, and GPU-bound stage workers never contend for resources or leak memory:


```mermaid
flowchart TB
    subgraph Driver["1. Driver Process (CLI / Orchestrator)"]
        direction TB
        CLI["cli.py (train | hpo)"]:::control
        VAL["validate_pipeline_dag()"]:::control
        RES["extract_search_spaces()\n& resolve_config_targets()"]:::control
        CLI --> VAL --> RES
    end

    subgraph ControlPlane["2. Ray Tune Control Plane (HPO Mode)"]
        direction TB
        TUNER["tune.Tuner\n(OptunaSearch +\nASHAScheduler)"]:::control
        PRUNER["BestTrialOnly\nCheckpointCallback\n(on_trial_complete)"]:::storage
        TUNER <--> PRUNER
    end

    subgraph PlacementGroup["3. Per-Trial Placement Group"]
        direction TB
        COORD["_run_hpo_trial Actor\n(1.0 CPU, 0.0 GPU)"]:::actor
        S0["_execute_isolated_stage\nStage 0 (CPU Worker)"]:::worker
        S1["_execute_isolated_stage\nStage 1 (GPU Worker)"]:::worker
        QUEUE[("RayQueue (IPC)")]:::actor

        COORD -->|"1. .remote()"| S0
        S0 -->|"DataPrepOutput"| COORD
        COORD -->|"2. .remote()"| S1
        S1 -->|"per-epoch metrics"| QUEUE
        QUEUE -.->|"poll 0.5s"| COORD
    end

    subgraph DetachedPlane["4. Cluster-Wide Detached Singleton"]
        direction TB
        PREP["_DatasetPrepCoordinator\n(MD5[:12] Named Actor)"]:::actor
        STORE[("PyArrow FileSystem\n(Local / S3 / GCS)")]:::storage
        PREP <-->|"Lock & Cache Check"| STORE
    end

    Driver --> ControlPlane
    ControlPlane -->|"Trial Config"| COORD
    COORD -->|"tune.report()"| ControlPlane
    S0 -->|"prepare() / cache hit"| PREP



```


---

## 3. Process Isolation & Placement Group Mechanics

### Per-Trial Coordinator (`_run_hpo_trial`)
In `src/distrops/orchestrator/hpo_orchestrator.py`, `tune.with_resources` wraps `_run_hpo_trial` inside a `PlacementGroupFactory` requesting `[{"CPU": trial_cpu, "GPU": trial_gpu}]` while restricting the coordinator trainable itself to `{"CPU": 1, "GPU": 0}`.

* **Why `0.0 GPU` on the Coordinator:** Keeps the entire `trial_gpu` budget available for child stage tasks spawned inside that trial's Placement Group without deadlocking or fragmenting CUDA contexts. Because the coordinator only schedules tasks onto child worker processes, it should never allocate GPU resources to itself.

### Stateless Stage Workers (`_execute_isolated_stage`)
In `src/distrops/orchestrator/engine.py`, `PipelineOrchestrator.run()` dispatches every stage as a stateless `@ray.remote` function (`_execute_isolated_stage.options(num_cpus=..., num_gpus=...).remote(...)`):

1. **Worker Hydration:** Calls `load_plugins()` and `resolve_config_targets()` inside the worker process so `nn.Module` weights and optimizers are instantiated directly on the target node rather than pickled over the network.

2. **Signature Filtering:** Inspects `workflow_instance.__call__` via `inspect.signature` and passes only matching keys from `execution_context` (unless `**kwargs` is accepted).

3. **CUDA & Host Memory Release:** When `_execute_isolated_stage` exits, Ray reclaims the worker's CUDA context and host RAM before the next stage begins.

---

## 4. Cluster-Wide Idempotent Data Synchronization (`_DatasetPrepCoordinator`)

In `src/distrops/task/hugging_face_llm_data_preprocess.py`, concurrent HPO trials share Stage 0 preprocessing without race conditions via a **named detached Ray actor**:

1. **Deterministic Actor Naming:** `normalize_uri(output_dir)` and `max_samples` are hashed (`MD5[:12]`) to construct `actor_name = f"prep_coordinator_{dir_hash}"`.

2. **Atomic Get-or-Create:** `HuggingFaceDataWorkflow` instantiates `_DatasetPrepCoordinator.options(name=actor_name, namespace="distrops", get_if_exists=True, lifetime="detached").remote(...)`.


```mermaid
flowchart TB
    T1["Concurrent Trial A & Trial B\nHash normalize_uri(output_dir)\n+ max_samples -> MD5[:12]"]:::worker
    GCS["Ray GCS Named Actor\nname='prep_coordinator_{hash}'\nget_if_exists=True, detached"]:::control
    LOCK["Serialized Actor Execution\n_DatasetPrepCoordinator\n.prepare()"]:::actor
    CHECK{"uri_exists(train_path)\n&& uri_exists(test_path)?"}:::control
    MISS["Cache Miss:\n1. Tokenize to temp files\n2. move_uri(tmp -> final)"]:::actor
    HIT["Cache Hit:\nReturn (train_path,\ntest_path)"]:::storage

    T1 --> GCS --> LOCK --> CHECK
    CHECK -->|"No (First Trial)"| MISS --> HIT
    CHECK -->|"Yes (Subsequent)"| HIT


```



3. **Single-Writer Serialization & Orphan Cleanup:** Inside `_DatasetPrepCoordinator.ensure_prepared(...)`:

    * Checks `uri_exists(train_path)` and `uri_exists(test_path)`. On a cache hit, it returns the paths immediately.
    
    * On a cache miss, it runs `cleanup_stale_tmp_files(normalized_output_dir)` to remove any orphaned `*.tmp` files left by crashed workers, tokenizes splits into unique temporary files and promotes them atomically via `move_uri(...)`, preventing concurrent readers from observing partial files.

---

## 5. Live Metric Inter-Process Communication & TensorBoard Parity

`PipelineOrchestrator.run()` accepts optional `metrics_queue` and `report_fn` hooks:

* **Inside `GradientDescentTask`:** At the end of each epoch, the worker pushes `{"training_iteration", "eval_loss", "eval_accuracy", "checkpoint_point"}` onto `metrics_queue`.

* **Polling Loop (`engine.py`):** While awaiting `ray.wait([stage_ref], timeout=0.5)`, the orchestrator drains `metrics_queue` and invokes `report_fn(payload)`. Immediately after `ray.wait` returns `ready`, a final `while not metrics_queue.empty():` pass drains any remaining items so the final epoch's `checkpoint_point` is never dropped when a worker pushes and exits within the same polling interval:

  * **In `distrops hpo` (`hpo_orchestrator.py`):** `report_fn` packages `checkpoint_point` via `Checkpoint.from_directory(...)` and calls `tune.report(metrics, checkpoint=tune_ckpt)`, feeding live metrics to `ASHAScheduler` mid-run.

  * **In `distrops train` (`train_orchestrator.py`):** `report_fn` writes scalars to `tensorboardX.SummaryWriter` and syncs event files to `storage_path` (supporting both local disk and `s3://`/`gs://`).


```mermaid
flowchart TB
    S0_START["Stage 0 Dispatch\n_execute_isolated_stage(\nnum_gpus=0)"]:::control
    S0_HYDRATE["Worker Hydration\nload_plugins() +\nresolve_config_targets()"]:::worker
    S0_EXIT["Return DataPrepOutput\nWorker Exits\n(Host RAM Reclaimed)"]:::worker

    S1_START["Stage 1 Dispatch\n_execute_isolated_stage(\nnum_gpus=trial_gpu)"]:::control
    S1_HYDRATE["Instantiate nn.Module\n& Optimizer directly\non target GPU node"]:::worker
    LOOP["Epoch End: Push metrics &\ncheckpoint_point\n-> RayQueue"]:::actor
    POLL["Orchestrator Polls RayQueue\nray.wait(timeout=0.5s)\n-> report_fn()"]:::actor

    HPO_PATH["distrops hpo:\nCheckpoint.from_directory()\n-> tune.report()"]:::storage
    TRAIN_PATH["distrops train:\nSummaryWriter.add_scalar()\n-> sync storage_path"]:::storage
    S1_EXIT["Stage 1 Complete\nWorker Exits\n(CUDA & VRAM Reclaimed)"]:::worker

    S0_START --> S0_HYDRATE --> S0_EXIT --> S1_START --> S1_HYDRATE --> LOOP --> POLL
    POLL --> HPO_PATH
    POLL --> TRAIN_PATH
    HPO_PATH & TRAIN_PATH --> S1_EXIT



```


---

## 6. Two-Tier Checkpoint Lifecycle & Storage Hygiene

All path operations route through `src/distrops/utils/uri_utils.py` (`normalize_uri`, `join_uri`, `uri_exists`, `move_uri`, `save_torch_state_dict`, `delete_uri_dir`) backed by `pyarrow.fs.FileSystem.from_uri(...)`:

1. **Tier 1 — Ephemeral Staging Cleanup (`delete_uri_dir`):**

    * During `distrops hpo`, `PipelineOrchestrator` defaults `checkpoint_dir` to `<storage_path>/<experiment_name>/.staging_checkpoints`.

    * Immediately after `tune.report(..., checkpoint=tune_ckpt)` copies `<staging>/_<run_id>` into Ray Tune's trial directory, `_report_live_with_checkpoint` calls `delete_uri_dir(ckpt_dir, prune_empty_parent=True)` to remove `_<run_id>` and prune `.staging_checkpoints` once empty.
    
2. **Tier 2 — Global Sweep Pruning (`BestTrialOnlyCheckpointCallback`):**

    * In `src/distrops/callbacks/callback_utils.py`, `on_trial_complete` compares finite `metric` scores (breaking ties deterministically by `trial_id`).
    
    * Whenever a new global best trial completes, the previous best trial's checkpoint directory is removed; suboptimal or ASHA-pruned trials have their checkpoints deleted immediately upon completion.

```mermaid
flowchart TB
    subgraph Tier1["Tier 1: Ephemeral Staging Cleanup"]
        direction TB
        STG["1. Epoch Saves Checkpoint\n{storage}/{exp}/\n.staging_checkpoints/_{run_id}"]:::storage
        CPY["2. Copied to Ray Tune Trial Dir\ntune.report(checkpoint=...)"]:::actor
        DEL1["3. Immediate Staging Cleanup\ndelete_uri_dir(ckpt_dir,\nprune_empty_parent=True)"]:::worker
        STG --> CPY --> DEL1
    end

    subgraph Tier2["Tier 2: Global Sweep Pruning"]
        direction TB
        CMP{"on_trial_complete()\nNew Global Best?"}:::control
        BEST["Yes: Evict Previous Best\nRetain Single Best Checkpoint"]:::worker
        WORSE["No / ASHA-Pruned:\nDelete Trial Dir Immediately"]:::actor
        CMP -->|"Score Improves"| BEST
        CMP -->|"Suboptimal / Pruned"| WORSE
    end

    Tier1 --> Tier2


```