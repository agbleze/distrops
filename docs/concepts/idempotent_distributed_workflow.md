# Idempotent Distributed Workflows & Process Isolation

Scaling multi-stage machine learning pipelines across concurrent hyperparameter trials introduces three classic distributed-systems failure modes: **GPU memory leaks across sequential stages**, **race conditions when multiple trials preprocess the same dataset**, and **unbounded disk exhaustion from trial checkpoints**.

`distrops` eliminates all three through strict process boundaries, deterministic cache synchronization, and bounded artifact lifecycles.


```mermaid
flowchart TB
    TRIALS["Concurrent HPO Trials\n(Isolated Placement Groups: trial_cpu, trial_gpu)"]:::storage

    subgraph Pillar1["1. Process & VRAM Isolation"]
        direction TB
        COORD["Trial Coordinator (1.0 CPU, 0.0 GPU)\nSequences Stage 0 -> Stage 1"]:::actor
        WORKERS["Stateless Stage Workers\nExit after stage -> Release CUDA & RAM"]:::worker
        COORD --> WORKERS
    end

    subgraph Pillar2["2. Cluster-Wide Idempotent Data Sync"]
        direction TB
        LOCK{"Detached Singleton\nCache Hit?"}:::control
        WRITE["Single-Writer Lock\nTemp Write -> Atomic Promote"]:::actor
        FAST["Fast-Path Bypass\nZero Duplicate Preprocessing"]:::worker
        LOCK -->|"Miss (1st Trial)"| WRITE
        LOCK -->|"Hit (Other Trials)"| FAST
    end

    subgraph Pillar3["3. Two-Tier Storage Hygiene"]
        direction TB
        STAGE["Tier 1: Ephemeral .staging_checkpoints\nTransferred -> Deleted Immediately"]:::worker
        PRUNE["Tier 2: Sweep-Level Pruning\nkeep_best_trial_only -> Max 1 Global Checkpoint"]:::storage
        STAGE --> PRUNE
    end

    TRIALS --> Pillar1
    WORKERS --> Pillar2
    WORKERS --> Pillar3
```

---

## 1. Two-Level Process & Resource Isolation

Rather than running data ingestion, preprocessing, and gradient descent inside a single long-lived Python process, `distrops` separates trial coordination from stage compute:

| Execution Layer | Resource Allocation | Lifecycle & Memory Guarantee |
| :--- | :--- | :--- |
| **Per-Trial Coordinator** | `1.0 CPU, 0.0 GPU` inside the trial's `PlacementGroup` | Sequences stages (`Stage 0 → Stage N`), pipes `pipeline_state` outputs, and streams live epoch metrics without holding GPU VRAM. |
| **Stateless Stage Workers** | Stage `resources.cpu`, `resources.gpu` (`≤` trial budget) | Each stage executes in an isolated worker process. Upon stage completion, CUDA contexts, PyTorch allocators, and host buffers are released cleanly before the next stage claims resources. |

### Placement Group Enforcement (`trial_cpu` / `trial_gpu`)
During `distrops hpo`, each trial reserves an explicit resource envelope (`infrastructure.trial_cpu`, `infrastructure.trial_gpu`) via a Ray Placement Group before execution begins. Fractional GPU allocations (e.g., `trial_gpu: 0.5`) allow multiple trials to share a single physical GPU safely without memory oversubscription deadlocks.

---

## 2. Cluster-Wide Idempotent Data Synchronization

In a multi-trial hyperparameter sweep, Stage 0 (`prepare_huggingface_data`) typically runs the exact same deterministic tokenization across every trial. Without synchronization, 8 concurrent trials would simultaneously download the dataset and overwrite the same Parquet files.

`distrops` enforces **single-writer idempotency** across the entire cluster:

1. **Canonical Cache Key:** `output_dir` is normalized across local paths and cloud URIs (`s3://`, `gs://`) and hashed with `max_samples` to produce a deterministic cache identity.

2. **Cluster Singleton Serialization:** Concurrent trials targeting the same task (example preprocessing with `prepare_huggingface_data` task) synchronize through a named detached Ray coordinator actor:
    * **Fast-Path Hit:** If target file paths already exist, all trials bypass preprocessing immediately.

    * **Single-Writer Lock:** On a cache miss, the first arriving trial executes the task (e.g tokenization via `prepare_huggingface_data` task) while concurrent trials wait without claiming GPUs.

3. **Atomic Object Promotion:** Preprocessed data (Tokenized splits) are written to unique temporary files and promoted atomically to target file path via filesystem-agnostic operations—guaranteeing downstream workers never read half-written Parquet files.

---

## 3. Two-Tier Checkpoint Hygiene & Storage Bounds

To prevent multi-trial sweeps from exhausting local disks or cloud object buckets while preserving full experiment telemetry, `distrops` enforces a two-tier checkpoint lifecycle:

* **Tier 1 — Ephemeral Trial Staging:** During `distrops hpo`, tasks write intermediate checkpoints to `<storage_path>/<experiment_name>/.staging_checkpoints/_<run_id>`, transfer ownership to the tuning library's trial directory (e.g., Ray Tune `checkpoint_00000x`), and immediately delete the staging directory (and its empty parent) across both local and cloud filesystems.


* **Tier 2 — Sweep-Level Pruning (`keep_best_trial_only`):**
    * When `keep_best_trial_only: true` (default), suboptimal and early-stopped trials have their heavy `checkpoint_00000x` directories deleted immediately upon trial completion, keeping **at most 1 global best checkpoint** on disk while preserving lightweight `params.json`, `progress.csv`, and TensorBoard `events*` files for every trial.
    * When `keep_best_trial_only: false`, each trial retains its single best `checkpoint_00000x` directory alongside its telemetry logs.
    * During single-run `distrops train`, checkpoints persist directly at `<storage_path>/<experiment_name>/checkpoints/_<run_id>/best_model.pt`.

---

## Related Concepts

* [**Pre-Flight DAG & Configuration Validation**](preflight_validation.md) — How `distrops` verifies stage contracts and resource configs before cluster allocation.
* [**Resource & Placement Sizing**](../configuration/dynamic_resource.md) — Guidelines for sizing `trial_cpu`, `trial_gpu`, and per-stage worker resources.

