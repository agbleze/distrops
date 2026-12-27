![GitHub Actions Workflow Status](https://img.shields.io/github/actions/workflow/status/agbleze/distrops/.github%2Fworkflows%2Fci-cd.yml)
![GitHub Tag](https://img.shields.io/github/v/tag/agbleze/distrops)
![GitHub Release](https://img.shields.io/github/v/release/agbleze/distrops?color=%2314B8A6)
[![Docs Deploy](https://img.shields.io/github/actions/workflow/status/agbleze/distrops/.github%2Fworkflows%2Fdocs.yml?label=docs&color=blue)](https://agbleze.github.io/distrops/)
![Docs Deploy](https://img.shields.io/github/actions/workflow/status/agbleze/distrops/.github%2Fworkflows%2Flinter.yml?label=Linter&color=yellow)
![GitHub License](https://img.shields.io/github/license/agbleze/distrops?color=%23132238)


<p align="center">
  <img src="https://raw.githubusercontent.com/agbleze/distrops/main/docs/assets/logo/logo.svg" alt="Distrops" width="600" />
</p>


<h3 align="center">Plug bespoke Python research modules into the ML ecosystem and execute at distributed scale — <em>Just Declare</em>.</h3>

<p align="center">
  <a href="https://agbleze.github.io/distrops/dev/"><strong>Documentation</strong></a> ·
  <a href="https://agbleze.github.io/distrops/dev/tutorials/getting_started/"><strong>Quickstart</strong></a> ·
  <a href="https://agbleze.github.io/distrops/dev/how_to/how_to_register_plugin/"><strong>Plugin Guide</strong></a> ·
  <a href="https://agbleze.github.io/distrops/dev/developer_notes/architecture/"><strong>Architecture</strong></a>
</p>

---

## Why `distrops`?

Scaling Machine Learning (ML) workflows from single experiment execution to distributed Hyperparameter Optimization (HPO) sweeps usually forces an uncomfortable trade-off between **schema-locked frameworks** (which restrict custom models, losses, and multi-stage pipelines) and **raw distributed plumbing** (which forces teams to rewrite GPU isolation, data caching, and checkpoint cleanup for every project).

`distrops` bridges both worlds on top of **Ray**:

* **Leverage (`L`):** Compose existing PyTorch, Hugging Face, Optuna, Scikit-Learn and other ML ecosystem objects directly from YAML via `_target_`, `_partial_`, and namespace-isolated registries.
* **Experiment (`E`):** Drop in custom `.py` scripts, `@registry.register` components, or installable wheels with zero framework lock-in.
* **Scale (`S`):** Execute multi-stage pipelines across fractional GPUs with compile-time `TypedDict` validation, idempotent dataset caching, and global checkpoint pruning.

---


## Getting Started

### Installation

```bash
pip install distrops
```

You can install development version from github following the instructions below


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

## 60-Second Quickstart

### 1. Declare a Deterministic Workflow (`config/train.yml`)

[Sample config to train a model](https://github.com/agbleze/distrops/blob/main/config/train_config.yml)

Snapshot of the example config structure

```yaml
plugins:
  - "./my_plugin.py"

workflows:
  - name: "prepare_huggingface_data"
    _registry_: "tasks"
    resources: { cpu: 4, gpu: 0 }
    params:
      dataset_name: "legacy-datasets/banking77"
      pretrained_model_name_or_path: "bert-base-uncased"
      output_dir: "/tmp/shared/processed"

  - name: "gradient_descent"
    _registry_: "tasks"
    resources: { cpu: 2, gpu: 0.5 }
    params:
      # train_data_path & test_data_path auto-wired from Stage 0's TypedDict output
      epochs: 5
      model:
        _target_: "my_plugin.BespokeClassifier"
        num_classes: 77
      optimizer:
        _target_: "torch.optim.AdamW"
        _partial_: true
        lr: 1.0e-3
```

### Run Model Training

```bash
# 1. Validate & run a deterministic single baseline
distrops train --config_path config/train.yml
```


### Run a distributed HPO sweep

Asynchronous Hyperparameter Sweep requires annotating the config yaml with `hpo_bounds` & `_search_space_: true`.

[Sample config for distributed hyperparameter search sweep](https://github.com/agbleze/distrops/blob/main/config/hpo_config.yml)


```
distrops hpo --config_path config/hpo.yml
```

### Observability & Performance Monitoring

`distrops` model training and hyperparameter tuning workflows natively output non-blocking scalar event files to a decoupled storage mount, enabling comprehensive experiment tracing without adding overhead inside the active model training loops.

1. Launch your visual telemetry background server pointing to your shared results path:

```bash
tensorboard --logdir /tmp/ray_results --host 0.0.0.0 --port 6006 --reload_interval 5
```

2. Open your web browser and navigate to `http://localhost:6006/` to monitor model training performance metrics 


> **Next:** See the [**Getting Started Tutorial**](https://agbleze.github.io/distrops/dev/tutorials/getting_started/) for the complete guide which include manifest, plugins, execution and TensorBoard monitoring.



## Execution & Isolation Architecture

`distrops` audits YAML manifests statically on the driver before claiming a single GPU, then isolates trial coordination (`0.0 GPU`) from stateless stage workers (`<= trial_gpu`):


```mermaid
flowchart TB
    subgraph Driver["A. Driver & Ray Tune Control Plane"]
        direction TB
        CFG["YAML Manifest\n(_target_, _partial_, _registry_)"]:::control
        VAL["Pre-Flight Static Validator\n(Signature & TypedDict Audit)"]:::control
        TUNE["Orchestrator / Ray Tune\n(Optuna + ASHA + Best-Trial Pruner)"]:::control
        CFG --> VAL --> TUNE
    end

    subgraph PG["B. Isolated Per-Trial Placement Group (trial_cpu, trial_gpu)"]
        direction TB
        COORD["Trial Coordinator Actor\n(_run_hpo_trial | 1 CPU, 0 GPU)"]:::actor
        S0["Stage 0: Data Prep Worker\n(Stateless CPU Worker | 0 GPU)"]:::worker
        S1["Stage 1: Training Worker\n(Isolated GPU Worker | <= trial_gpu)"]:::worker

        COORD -->|"1. Dispatch"| S0
        S0 -->|"3. TypedDict Output"| COORD
        COORD -->|"4. Pipe State + Dispatch"| S1
        S1 -.->|"5. Live Metrics (RayQueue)"| COORD
    end

    subgraph Singleton["C. Cluster-Wide Detached Singleton & Storage"]
        direction TB
        PREP["_DatasetPrepCoordinator\n(MD5 Named Actor | Single-Writer Lock)"]:::actor
        FS[("PyArrow FileSystem (Local / S3 / GCS)\nAtomic Parquet + Global Best Checkpoint")]:::storage
        PREP <--> FS
    end

    TUNE -->|"Spawn Trial PG"| COORD
    S0 <-->|"2. Cache Hit / Atomic Write"| PREP
    COORD -->|"6. tune.report(metrics + checkpoint)"| TUNE

    classDef control fill:#eff6ff,stroke:#3b82f6,stroke-width:1.5px,color:#0f172a;
    classDef actor fill:#fffbeb,stroke:#f59e0b,stroke-width:1.8px,color:#0f172a;
    classDef worker fill:#f0fdfa,stroke:#0d9488,stroke-width:1.5px,color:#0f172a;
    classDef storage fill:#f8fafc,stroke:#475569,stroke-width:1.5px,color:#0f172a;
```


See the [System Architecture & Internals](https://agbleze.github.io/distrops/dev/developer_notes/architecture/) guide for placement group mechanics, `TypedDict` graph compilation, and storage lifecycle details.

---

## Documentation

* [**Overview & Philosophy**](https://agbleze.github.io/distrops/dev/) — Architectural and core design commitments.
* [**Building & Distributing Plugins**](https://agbleze.github.io/distrops/dev/how_to/how_to_register_plugin/) — Standalone scripts, `@registry.register`, and `.whl` packages.
* [**Stage Interface Contracts**](https://agbleze.github.io/distrops/dev/how_to/define_interface_contracts/) — Wiring multi-stage DAGs with `TypedDict` annotations.
* [**Pre-Flight Validation & Internals**](https://agbleze.github.io/distrops/dev/concepts/preflight_validation/) — Static DAG compilation and distributed runtime guarantees.
* [**Composing Multi-Stage Workflow from Tasks**](https://agbleze.github.io/distrops/dev/how_to/compose_workflow_from_tasks/) - Author workflows
---

## Contributing

Contributions are welcome—please review the [Contributing Guide](CONTRIBUTING.md) and [Code of Conduct](CONDUCT.md).  [Follow the guide for fast and easy contribution](https://agbleze.github.io/distrops/dev/developer_notes/contributing/)


## License

Licensed under the [MIT License](LICENSE). Created by Linus Agbleze.


## Credits

`distrops` was created with [`cookiecutter`](https://cookiecutter.readthedocs.io/en/latest/) and the `py-pkgs-cookiecutter` [template](https://github.com/py-pkgs/py-pkgs-cookiecutter).
