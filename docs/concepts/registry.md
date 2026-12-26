# Registry Interface (`distrops.registry`)

**Module:** `distrops.registry.registry`  
**Singleton Instance:** `registry`

`distrops` uses a **centralized, namespace-isolated registry** to decouple declarative YAML manifests from concrete Python implementations. Rather than hardcoding class references inside orchestration logic, components register themselves under concise string aliases (`"gradient_descent"`, `"prepare_huggingface_data"`) in a define namespace (`tasks`, `workflow`) or resolve directly via standard Python import dot-paths.

---

```mermaid
flowchart TB
    subgraph Hydration["1. Cluster-Wide Singleton Hydration (Driver & Remote Workers)"]
        direction TB
        PLUG["Plugin Sources\n(@registry.register / distrops_plugin_*)"]:::storage
        LOAD["load_plugins()\nRuns on Driver & Every Ray Worker"]:::worker
        REG["registry Singleton\nNamespaces: tasks | workflows | models | data_loaders"]:::actor
        PLUG --> LOAD --> REG
    end

    subgraph Lookup["2. Deterministic Symbol Resolution"]
        direction TB
        YAML["YAML Declaration\nname / _target_ + _registry_"]:::storage
        GET["Step 1: Explicit Namespace Lookup\nregistry.get(name, registry_name)"]:::control
        HIT{"Found in\nNamespace?"}:::control
        RET["Return Registered\nClass or Callable"]:::worker
        FALLBACK["Step 2: importlib Fallback\nImport dot-path or raise KeyError"]:::actor

        YAML --> GET --> HIT
        HIT -->|"Yes"| RET
        HIT -->|"No"| FALLBACK
    end

    REG -.->|"Queries Namespace"| GET

```

## Built-In Registry Namespaces

`distrops` partitions registered symbols into isolated namespaces so tasks, models, and data loaders never collide even if they share identical short names:

| Namespace (`registry_name`) | Intended Component Type | Built-In Registered Entries |
| :--- | :--- | :--- |
| **`tasks`** | Atomic execution stages implementing `__call__(...) -> TypedDict` | `"prepare_huggingface_data"`, `"gradient_descent"` |
| **`workflows`** | Composite workflows, custom loss modules, or pipeline stages | User-registered workflows and losses |
| **`models`** | PyTorch `nn.Module` architectures or model factory functions | User-registered model classes/factories |
| **`data_loaders`** | Custom dataset ingestion and batching callables | User-registered data loaders |

*(Custom namespaces can also be created dynamically by passing any string to `registry_name=...`.)*

---

## Resolution Precedence & Fallback Rules

Whenever `distrops` resolves a stage `name` or a nested `_target_` dictionary, it follows a deterministic two-step lookup:

1. **Explicit Registry Lookup:** Checks the target namespace (`_registry_`, defaulting to `"workflows"` for top-level stages) for an exact string match (`registry.get(name, registry_name)`).
2. **Dynamic Import Fallback:** If `name` is not found in the specified namespace, `distrops` treats `name` as a fully qualified Python import dot-path (e.g., `"torch.optim.AdamW"` or `"distrops_plugin_bespoke_net.BespokeClassifier"`) and imports the attribute via `importlib`. If neither succeeds, it raises a `KeyError` listing all valid symbols registered in that namespace.

---

## Programmatic Registration API

### Decorator Registration (`@registry.register`)

Attach `@registry.register` to any class or callable to expose it under a short alias:

```python
    from distrops.registry.registry import registry
    import torch.nn as nn

    @registry.register(name="mlp_classifier", registry_name="models")
    class MLPClassifier(nn.Module):
        def __init__(self, in_features: int, num_classes: int):
            super().__init__()
            self.fc = nn.Linear(in_features, num_classes)

        def forward(self, x):
            return self.fc(x)
```

### Inspecting Registered Symbols

You can query registered components programmatically on the driver or inside tests:

!!!example
    ```python
        from distrops.registry.registry import registry
        # Retrieve a registered class or callable
        task_cls = registry.get("gradient_descent", registry_name="tasks")

        # List all registered names inside a namespace
        available_tasks = registry.list_registered("tasks")

    ```
---

## Declaring Registry Entries in YAML

Specify `_registry_:` to define the registry to access object or task from. For tasks defined in workflows, `name:` (for workflow stages) is use to access the name of registered task. For importable objects, `_target_:` is used to reference the import resolution path for python:

!!!example
    ```yaml
        plugins:
        - "/tmp/shared/plugins/mlp_plugin.py"

        workflows:
        - name: "gradient_descent"
            _registry_: "tasks"
            resources: { cpu: 2, gpu: 0.5 }
            params:
            epochs: 5
            model:
                _target_: "mlp_classifier"
                _registry_: "models"
                in_features: 16
                num_classes: 4
            optimizer:
                _target_: "torch.optim.AdamW"   # Falls back to importlib (no _registry_ needed)
                _partial_: true
                lr: 1.0e-3
    ```
---

## Distributed Cluster Consistency

Because remote Ray workers spawn in fresh processes, `distrops` automatically invokes `load_plugins()` on **both** the driver node and every remote worker prior to resolving any `_registry_` or `_target_` symbol—guaranteeing identical registry state across every node in the cluster.

---

## Related Pages

* [**Building & Distributing Plugins**](../how_to/how_to_register_plugin.md) — Compare `@registry.register` plugins against zero-dependency `distrops_plugin_*` scripts and installable `.whl` packages.
* [**Declaring Entities & Meta-Keys**](../configuration/declaring_objects.md) — Full specification for `_target_`, `_partial_`, `_search_space_`, and `_registry_`.

