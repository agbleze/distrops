# Building & Distributing Plugins

`distrops` is engineered around an **open-world extension model**. Rather than forcing researchers and ML engineers to subclass rigid framework trainers or modify core orchestration source code, `distrops` supports **three progressive levels of integration**—ranging from zero-dependency standalone scripts to registered ecosystem plugins and installable Python packages. None of these require modifying `distrops` codebase but rather working in your own environment. `distrops` treats user-authored PyTorch modules, loss functions, data loaders, general python objects and multi-stage tasks as first-class plugins resolved dynamically at runtime across the Ray cluster.

In this article, we will demonstrate interfacing plugins with distrops by writing custom models, losses, data loaders, or single tasks across the 3 integration patterns.

---

## Architectural Design: Distributed Hydration Without Closure Drift

In distributed computing frameworks built on Ray, custom user code commonly fails due to **serialization drift** (`cloudpickle` capturing local closure state) or **`ModuleNotFoundError`** when remote worker processes deserialize task definitions on separate nodes.

`distrops` solves this through a three-phase lifecycle:

1. **Deterministic Driver Registration (`@registry.register`):** Components register themselves into isolated namespaces (`tasks`, `workflows`, `models`, `data_loaders`) define by user.
2. **Driver Pre-Flight Resolution:** Before allocating cluster resources, `PipelineOrchestrator` runs `load_plugins()` and invokes `validate_pipeline_dag()` to verify all `_registry_` entries, `_target_` dot-paths, and task signatures.
3. **Idempotent Worker Hydration:** Inside every isolated `@ray.remote` worker process (`_execute_isolated_stage`), `distrops` executes `load_plugins()` prior to symbol resolution. Because every worker hydrates the exact same module paths independently, objects remain stateless, lightweight, and immune to closure-capture bottlenecks.

---

## Choosing the right integration pattern

```mermaid
flowchart TB
    subgraph Patterns["Three Open-World Extension Patterns"]
        direction TB
        P1["1. Registered Plugin\n@registry.register(name, registry_name)"]:::actor
        P2["2. Zero-Dependency .py Script\ndistrops_plugin_<stem> + cloudpickle by value"]:::worker
        P3["3. Installable Python Wheel (.whl)\nStandard Python package on cluster"]:::storage
    end

    HYDRATE["Idempotent Hydration: load_plugins()\nRuns independently on Driver & Remote Ray Workers"]:::control
    RESOLVE["Runtime Symbol Resolution\nregistry.get() or importlib dot-path"]:::worker

    P1 & P2 & P3 --> HYDRATE --> RESOLVE
```


| Integration Pattern | Framework Coupling | How It Is Referenced in YAML | Best For |
| :--- | :--- | :--- | :--- |
| **1. Registered Plugin (`@registry.register`)** | Imports `registry` from `distrops` | Use `registry_name` argument passed to @registry.register as value to `_registry_` or can be omitted if it matches the parent key. To reference the object, use value passed to `name` argument in `@registry.register` Short alias (`name: "focal_loss"`, `_registry_: "workflows"`) | Shared team repositories, standardized internal building blocks, and concise YAML configs. |
| **2. Zero-Dependency Standalone Script** | **Zero `distrops` imports** (100% pure Python / PyTorch) | Dynamic module dot-path (`_target_: "distrops_plugin_<name>.MyClass"`) | Rapid prototyping, bringing your own research scripts into `distrops` without modifying framework code. |
| **3. Installable Python Package (`.whl`)** | Optional (or zero) `distrops` imports | Standard package dot-path (`_target_: "my_org_ml.models.ResNetBlock"`) | Production multi-node Ray clusters, versioned library distribution, and CI/CD-tested extensions. |

---

## Pattern 1: Registered Plugins (`@registry.register`)

When you want clean, memorable aliases in your YAML manifests—or want to publish reusable components into `distrops`'s named registries (`tasks`, `workflows`, `models`, `data_loaders`)—decorate your classes or functions with `@registry.register(...)` and list the file path or module name under `plugins:`.

#### 1. Define & Register Components (`plugins/custom_blocks.py`)
!!! tip 
    Note that, the name chosen by the user to refer to the custom model architecture `GatedResidualMLP` and the registry to register it in are provided to `@registry.register` decorator as "gated_residual_mlp" and "models" respectively.

```python
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from distrops.registry.registry import registry


    @registry.register(name="gated_residual_mlp", registry_name="models")
    class GatedResidualMLP(nn.Module):
        """Two-layer gated residual network for tabular or embedding classification."""

        def __init__(self, in_features: int, hidden_dim: int, num_classes: int, dropout: float = 0.1):
            super().__init__()
            self.input_proj = nn.Linear(in_features, hidden_dim)
            self.gate = nn.Linear(hidden_dim, hidden_dim)
            self.dropout = nn.Dropout(dropout)
            self.head = nn.Linear(hidden_dim, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.gelu(self.input_proj(x))
            h = h * torch.sigmoid(self.gate(h))
            return self.head(self.dropout(h))


    @registry.register(name="focal_cross_entropy", registry_name="workflows")
    class FocalCrossEntropyLoss(nn.Module):
        """Class-imbalance aware focal loss compatible with GradientDescentTask."""

        def __init__(self, gamma: float = 2.0):
            super().__init__()
            self.gamma = gamma

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            ce_loss = F.cross_entropy(logits, targets, reduction="none")
            pt = torch.exp(-ce_loss)
            return (((1.0 - pt) ** self.gamma) * ce_loss).mean()
```

#### 2. Reference by Short Registry Name in YAML
!!!tip 
    Note how the full path to the file containing the custom code ("/mnt/shared/plugins/custom_blocks.py") 
    defining the objects we want to use is passed to 
    `plugins`, then the registered object is refered to using `_target_: "gated_residual_mlp"` and the registry to 
    access it from is defined with `_registry_: "models"`. The references made in the configuration file directly corresponds 
    to what is define in the plugins (python module files).

!!! example

    ```yaml
        plugins:
          - "/mnt/shared/plugins/custom_blocks.py"

        workflows:
          - name: "gradient_descent"
            _registry_: "tasks"
            resources:
              cpu: 2
              gpu: 0.5
            params:
              train_data_path: "/mnt/shared/data/train.parquet"
              test_data_path: "/mnt/shared/data/test.parquet"
              epochs: 5
              batch_size: 32
              model:
                _target_: "gated_residual_mlp"
                _registry_: "models"
                in_features: 4
                hidden_dim: 64
                num_classes: 2
              optimizer:
                _target_: "torch.optim.AdamW"
                _partial_: true
                lr: 1.0e-3
              loss:
                _target_: "focal_cross_entropy"
                _registry_: "workflows"
                gamma: 2.0
    ```
---

## Pattern 2: Zero-Dependency Standalone Scripts (`distrops_plugin_*`)

If you already have standalone python scripts which may contain objects such as PyTorch models, custom loss functions, or task callables—and **do not want to couple them to `distrops` imports**—you can load the `.py` file directly via `plugins:` **without decorating anything**.

### How Dynamic Module Naming & Serialization Work Under the Hood

When `load_plugins()` loads a local `.py` file path, `distrops`:

1. Imports it into `sys.modules` under a deterministic module namespace prefixed with **`distrops_plugin_`**.

2. Registers the module with **`ray.cloudpickle.register_pickle_by_value(module)`**, serializing your classes and functions by value across Ray's object store so remote workers execute them even without shared NFS mounts.

#### 1. Write Pure Python / PyTorch (`tmp/research/bespoke_net.py`)

!!! tip
    ### Notice: Zero imports from `distrops` required!

    ```python
    import torch
    import torch.nn as nn


    class BespokeClassifier(nn.Module):
        def __init__(self, in_features: int, num_classes: int):
            super().__init__()
            self.fc = nn.Linear(in_features, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)
    ```

#### 2. Reference via `distrops_plugin_<module_name>.*` in YAML
!!! tip

    Note how the python file full path (tmp/research/bespoke_net.py) containing the custom model to be used (BespokeClassifier) 
    is listed in `plugins` in the configuration. It is then directly reference for use in the configuration model block by declaring its 
    import path as a discoverable plugin in distrops `_target_: distrops_plugin_bespoke_net.BespokeClassifier`.

    So `../bespoke_net.py` maps to `distrops_plugin_bespoke_net` as the module, 
    then the python object (class, function) which is BespokeClassifier can be accessed with pythonic dot notation.

!!! example
    ```yaml
        plugins:
          - "/tmp/research/bespoke_net.py"

        workflows:
          - name: "gradient_descent"
            _registry_: "tasks"
            resources:
              cpu: 2
              gpu: 0.5
            params:
              train_data_path: "/mnt/shared/data/train.parquet"
              test_data_path: "/mnt/shared/data/test.parquet"
              epochs: 3
              batch_size: 16
              model:
                _target_: "distrops_plugin_bespoke_net.BespokeClassifier"
                in_features: 4
                num_classes: 2
              optimizer:
                _target_: "torch.optim.AdamW"
                _partial_: true
                lr: 0.005
    ```
---

## Pattern 3: Installable Python Packages (`.whl`)

For production multi-node Ray clusters and versioned team libraries, package your custom Python codebase (models, data loaders, and tasks) as a standard installable Python wheel (`pip install my-org-ml-extensions`).


#### 1. Structure & Install Your Extension Package
Any python packaging tools and setup can be used to produce your installable package 

    my_org_ml/
    ├── pyproject.toml
    └── src/
        └── my_org_ml/
            ├── __init__.py
            ├── architectures.py
            └── losses.py

Install the package across your cluster environment:

    pip install my-org-ml-extensions


#### 2. Reference via Standard Import Dot-Path in YAML

Because `my_org_ml` is installed in the Python environment on every Ray node, **no `plugins:` entry or `_registry_` key is required** (unless you also decorated objects in it with `@registry.register` and list `"my_org_ml.architectures"` under `plugins:` to expose short aliases):

!!!tip
    Pay close attention to how reference to the object to use in the package is made using 
    ` _target_: "my_org_ml.architectures.HierarchicalTransformer"` and 
    `_target_: "my_org_ml.losses.LabelSmoothedFocalLoss"`

!!! example
    ```yaml
        workflows:
          - name: "gradient_descent"
            _registry_: "tasks"
            resources:
              cpu: 4
              gpu: 0.5
            params:
              train_data_path: "s3://my-org-bucket/datasets/train.parquet"
              test_data_path: "s3://my-org-bucket/datasets/test.parquet"
              epochs: 10
              batch_size: 64
              model:
                _target_: "my_org_ml.architectures.HierarchicalTransformer"
                hidden_size: 256
                num_layers: 4
              optimizer:
                _target_: "torch.optim.AdamW"
                _partial_: true
                lr: 3.0e-4
              loss:
                _target_: "my_org_ml.losses.LabelSmoothedFocalLoss"
                gamma: 1.5
    ```

---

## Design Invariants for Custom Models & Losses

* **Pure Constructor Signatures:** Every parameter declared in `__init__` (e.g., `in_features`, `gamma`) becomes directly configurable and tunable via `_search_space_: true` from YAML without writing glue code.

* **Standard Tensor Contracts:** `GradientDescentTask` automatically passes `model(inputs)` (or `model(**batch)` when `input_ids` is present) and invokes `loss(logits, targets)` whenever a custom `loss` `_target_` is declared.

---

## Production Packaging Best Practices

* **Prefer Installable Packages for Multi-Node Clusters:** While local `.py` paths work seamlessly on single-node machines and shared NFS mounts, packaging internal plugins as a standard Python wheel (`pip install my-org-distrops-plugins`) and referencing module dot-paths (`"my_org_distrops_plugins.losses"`) eliminates shared-mount latency across cloud Ray clusters.


## Next Steps

* [**Compose Multi-Stage Workflows**](../how_to/compose_workflow_from_tasks.md) — Learn how to chain built-in and custom plugin tasks into sequential workflow DAGs with compile-time `TypedDict` contracts.



* [**Define Interface Contracts**](../how_to/define_interface_contracts.md) — Deep dive into `TypedDict` return annotations and `pipeline_state` parameter binding.