![GitHub Actions Workflow Status](https://img.shields.io/github/actions/workflow/status/agbleze/distrops/.github%2Fworkflows%2Fci-cd.yml)
![GitHub Tag](https://img.shields.io/github/v/tag/agbleze/distrops)
![GitHub Release](https://img.shields.io/github/v/release/agbleze/distrops?color=%2314B8A6)
[![Docs Deploy](https://img.shields.io/github/actions/workflow/status/agbleze/distrops/.github%2Fworkflows%2Fdocs.yml?label=docs&color=blue)](https://agbleze.github.io/distrops/)
![Docs Deploy](https://img.shields.io/github/actions/workflow/status/agbleze/distrops/.github%2Fworkflows%2Flinter.yml?label=Linter&color=yellow)
![GitHub License](https://img.shields.io/github/license/agbleze/distrops?color=%23132238)


<p align="center">
  <img src="https://raw.githubusercontent.com/agbleze/distrops/main/docs/assets/logo/logo.svg" alt="Distrops" width="600" />
</p>


**distrops** (Distributed Training Operations) is a model-agnostic framework engineered to unify, scale, and automate distributed model training and asynchronous hyperparameter optimization sweeps. The framework provides a programmatic guardrail interface for machine learning workflow.

`distrops` provides a declarative, configuration-driven workflow spanning data access, model definition, hyperparameter configuration and the necessary orchestration logic for complete model training in a distributed manner. Whether you are fine-tuning a language transformer, training a computer vision backbone, or sweeping parameters across an ensemble of tabular gradient boosters, `distrops` assembles the building blocks, handles resource orchestration and trial lifecycle management uniformly as appropriate.



## The Unified Value Proposition

The distributed machine learning ecosystem often forces engineering teams to choose between two structural extremes:
*   **Raw Infrastructure Primitives:** Low-level clustering utilities provide infinite flexibility but burden developers with massive boilerplate, fragile orchestration logic, and intricate network serialization traps.
*   **Opaque No-Code Engines:** Monolithic configuration engines abstract away infrastructure but hide the underlying machine learning logic behind rigid schemas, making it difficult for research teams to inject custom modeling techniques, losses, or experimental architectures.

**`distrops` bridges this gap natively by acting as a programmatic, guardrailed platform layer.** 

`distrops` lets engineers write pure, uninhibited PyTorch, Hugging Face, or traditional statistical learning code in addition to providing direct access to those provided by existing frameworks. By simply attaching a `@REGISTRY` decorator or inheriting from a baseline blueprint, developers instantly gain access to robust distributed orchestration, hyperparameter tuning, and automated early stopping - leaving `distrops` to assemble them and orchestrate them with distributed computing engineering under the hood.



## Core Package Architecture & State Flow

`distrops` isolates the orchestration control layer from remote data streaming and execution worker threads. This guarantees that your main process remains lightweight and eliminates runtime function closure capture bottlenecks entirely. You declare the data and model to use (in case it is Open source) and they are access wi

```text
 1. DECLARATIVE ENTRYPOINT           2. UNIFIED ORCHESTRATION ENGINE (Driver State)
┌─────────────────────────┐         ┌────────────────────────────────────────────────┐
│  distrops CLI / YAML    │────────►│  • Parses Unified Context State Manifest       │
│  Context Manifest       │         │  • Computes Dynamic Multi-Tenant Resource Map  │
└─────────────────────────┘         │  • Drives Non-Blocking Optimization Strategies  │
                                    └───────────────────────┬────────────────────────┘
                                                            │
                                        ┌───────────────────┴───────────────────┐
                                        ▼ (Asynchronous Node Serialization)      ▼
                                ┌────────────────────────┐              ┌────────────────────────┐
                                │ WORKER NODE 00001      │              │ WORKER NODE 00002      │
                                ├────────────────────────┤              ├────────────────────────┤
                                │ • Lazy Module Imports  │              │ • Lazy Module Imports  │
                                │ • Stream Data Pipeline │              │ • Stream Data Pipeline │
                                │ • Gradient Update Loop │              │ • Gradient Update Loop │
                                │ • Direct I/O Telemetry │              │ • Direct I/O Telemetry │
                                └────────────────────────┘              └────────────────────────┘
```

*   **The Orchestration Engine (Driver):** Acts as the centralized cluster control tower. It ingests your declaration manifests, provisions multi-tenant system resource boundaries, schedules execution waves, and applies automated early-stopping heuristics based on historical trial performance.
*   **The Isolated Worker Engines:** Spin up dynamically within isolated hardware contexts. Workers execute lazy importing to initialize completely self-contained training graphs, native optimization routines, and direct, asynchronous telemetry event streaming.



## Key Capabilities & Framework Features

*   **Model-Agnostic Interface:** Standardized runtime execution loops capable of scaling deep NLP sequence networks, convolutional vision layers, or tabular tree models without modifying core orchestration source files.
*   **Multi-Tenant Fractional Resourcing:** Provisions explicit, fractional physical or virtual hardware slices (e.g., `0.50 GPU` blocks) to run parallel high-density optimization waves concurrently without triggering memory allocation collisions.
*   **Streaming Data Backpressure Mitigation:** Implements asynchronous, object-oriented collation data-loaders that stream raw data partitions lazily via zero-copy structures, enforcing hard system memory boundaries.
*   **Storage Boundary Hardening:** Enforces strict execution checkpoint limits to prune sub-optimal intermediate models in real-time, automatically tracking the absolute top-performing parameters while protecting drive space.
*   **Uniform Metric Telemetry Contracts:** Standardizes evaluation tracking flags across all distributed worker nodes, providing robust, non-blocking telemetry streaming that pipes logs straight to shared external visualization drives.



## Getting Started

### Installation
```bash
# Clone the core framework
git clone https://github.com/agbleze/distrops.git
cd distrops

# Install standard base package
pip install .

# Package installation with developer dependency (Includes unit test, linting, and formatting tools)
pip install -e ".[dev]"

# Package installation with Tensorboard visualization
pip install -e ".[dashboard]"

# Complete Package with all optional dependency Installation
pip install -e ".[all]"
```
*Note: The outer quotation marks are required in advanced shells like Zsh to prevent character-globbing evaluation errors.*



# Usage

## Command-Line Interface (CLI) Specification

`distrops` exposes a unified, brand-encapsulated CLI tool namespace. Trailing subcommands route execution dynamically to decoupled backend engines via an abstract subparsers routing layer.

### 1. Execute an Asynchronous Hyperparameter Sweep
Orchestrates a comprehensive distributed hyperparameter search sweep, evaluating parameter bounds and applying early-stopping rules based on a declarative YAML config manifest:
```bash
distrops hpo --config_filepath config/config.yml
```

### 2. Run a Single Baseline Trial
Trains a single model checkpoint against fixed, explicit parameters to establish baseline performance metrics:
```bash
distrops train --config_filepath config/config.yml
```

### 3. Trigger Post-Training Performance Optimizations
Traces, quantizes, or packages trained model artifacts to produce highly optimized, production-ready inference outputs:
```bash
distrops optimize --config_filepath config/config.yml
```


## Observability & Performance Monitoring

All `distrops` workflows natively output non-blocking scalar event files to a decoupled storage mount, enabling comprehensive experiment tracing without adding overhead inside the active model training loops.

1. Launch your visual telemetry background server pointing to your shared results path:
```bash
tensorboard --logdir_spec=experiment:/mnt/d/distributed_work/cluster_storage/ray-results/ --host 0.0.0.0 --reload_interval 5
```
2. Open your web browser and navigate to `http://localhost:6006/` to monitor model training performance metrics 



## Repository Structure

```text
distrops/
├── config/
│   └── config.yml              # Configuration for model training, resource and workflow configuration 
├── src/
│   └── distrops/               # package namespace
│       ├── __init__.py         # Package initialiazation & version flags
│       ├── runner.py           # CLI Subcommand traffic controller
│       ├── train_worker.py     # Self-contained worker execution engine
│       ├── data_loader.py      # Automated data streaming & collation layer
│       └── utils.py            # Package-wide YAML and system utilities
├── tests/
│   └── test_distrops.py        # Automated validation & unit testing pipelines
├── pyproject.toml              # Package build configuration & dependency matrix
├── monitor.sh                  # Bash script to launch tensorboard
├── run.sh                      # Bash script to run package
└── README.md
```


## Contributing

Interested in contributing? Check out the contributing guidelines. Please note that this project is released with a Code of Conduct. By contributing to this project, you agree to abide by its terms.

## License

`distrops` was created by Linus Agbleze. It is licensed under the terms of the MIT license.

## Credits

`distrops` was created with [`cookiecutter`](https://cookiecutter.readthedocs.io/en/latest/) and the `py-pkgs-cookiecutter` [template](https://github.com/py-pkgs/py-pkgs-cookiecutter).






## Distributed Execution & Process Isolation Architecture

`distrops` separates **lightweight orchestration** from **compute-heavy stage execution** using Ray's Placement Groups, Named Actors, and Stateless Task Worker Pools. This eliminates GPU deadlocks, prevents CUDA memory leaks between stages, and avoids redundant dataset downloads across parallel HPO trials.

```mermaid
flowchart TB
    subgraph Driver["Driver Node (CLI: distrops train / hpo)"]
        YAML["config.yml<br/>(_target_, _partial_, _search_space_)"]
        VAL["Dry-Run Validator<br/>(TypedDict & Signature Checks)"]
        TUNE["Ray Tune Controller<br/>(Optuna / HyperOpt / ASHA)"]
        YAML --> VAL --> TUNE
    end

    subgraph Singleton["Cluster-Wide Detached Singleton"]
        PREP["_DatasetPrepCoordinator<br/>(Named Detached Actor)<br/>Deterministic MD5 Lock + Atomic Parquet"]
    end

    subgraph PG1["Trial 1 Placement Group (0.5 GPU, 5 CPU)"]
        direction TB
        T1_COORD["Trial 1 Coordinator Actor<br/>(_run_hpo_trial | 1 CPU, 0 GPU)"]
        T1_S1["Stage 1: Data Prep Task<br/>(Stateless Worker | 4 CPU, 0 GPU)"]
        T1_S2["Stage 2: Gradient Descent Task<br/>(GPU Worker | 2 CPU, 0.5 GPU)"]
        
        T1_COORD -- "1. Dispatch" --> T1_S1
        T1_S1 -- "2. Ensure Cached" --> PREP
        PREP -- "3. Parquet Paths" --> T1_S1
        T1_S1 -- "4. TypedDict Output" --> T1_COORD
        T1_COORD -- "5. Dispatch + Pipe State" --> T1_S2
        T1_S2 -- "6. eval_loss / metrics" --> T1_COORD
    end

    subgraph PG2["Trial 2 Placement Group (0.5 GPU, 5 CPU — Concurrent)"]
        direction TB
        T2_COORD["Trial 2 Coordinator Actor<br/>(_run_hpo_trial | 1 CPU, 0 GPU)"]
        T2_S1["Stage 1: Data Prep Task<br/>(Stateless Worker | 4 CPU, 0 GPU)"]
        T2_S2["Stage 2: Gradient Descent Task<br/>(GPU Worker | 2 CPU, 0.5 GPU)"]

        T2_COORD -- "1. Dispatch" --> T2_S1
        T2_S1 -- "2. Fast-Path Cache Hit" --> PREP
        T2_S1 -- "3. Parquet Paths" --> T2_COORD
        T2_COORD -- "4. Dispatch + Pipe State" --> T2_S2
    end

    TUNE -- "Spawn Trial PG" --> T1_COORD
    TUNE -- "Spawn Trial PG" --> T2_COORD
    T1_COORD -- "tune.report(metrics)" --> TUNE
    T2_COORD -- "tune.report(metrics)" --> TUNE

    classDef driver fill:#1e293b,stroke:#38bdf8,stroke-width:2px,color:#f8fafc;
    classDef singleton fill:#312e81,stroke:#818cf8,stroke-width:2px,color:#f8fafc;
    classDef coord fill:#0f172a,stroke:#94a3b8,stroke-width:1.5px,color:#f8fafc;
    classDef worker fill:#064e3b,stroke:#34d399,stroke-width:1.5px,color:#f8fafc;

    class YAML,VAL,TUNE driver;
    class PREP singleton;
    class T1_COORD,T2_COORD coord;
    class T1_S1,T1_S2,T2_S1,T2_S2 worker;
```

### How Process Isolation & Worker Reuse Work

1. **Driver & Dry-Run Gatekeeper:** Before allocating cluster resources, `validate_pipeline_dag()` audits all `_target_` callables, `_partial_` bindings, and `TypedDict` stage contracts on the driver.
2. **Trial Coordinator Actors (`0.0 GPU`):** Each active HPO trial runs inside a dedicated Placement Group with a lightweight `0.0 GPU` coordinator actor (`_run_hpo_trial`) that pipes outputs sequentially from stage to stage.
3. **Cluster-Wide Detached Singleton (`_DatasetPrepCoordinator`):** Named deterministically via `MD5(output_dir)` with `lifetime="detached"`, this actor serializes dataset tokenization across all nodes so parallel trials share pre-built Parquet files without race conditions.
4. **Stateless Task Worker Pool (Warm Reuse):** Compute stages execute inside isolated `@ray.remote` worker processes (`_execute_isolated_stage`) with strict CPU/GPU fractional bounds (e.g., `0.5 GPU` per trial). Once a stage completes, its worker returns to Ray's warm pool for reuse by subsequent trials while freeing VRAM cleanly.
