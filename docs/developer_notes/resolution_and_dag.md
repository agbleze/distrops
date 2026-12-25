# Resolution Engine & Static DAG Compiler

This document details the compile-time validation, recursive symbol resolution, and hyperparameter search-space extraction internals implemented in `src/distrops/utils/config_utils.py`, `src/distrops/validation/dag_validator.py`, and `src/distrops/plugin/plugin.py`.

---

## 1. Pre-Flight Compilation Pipeline

Before initializing Ray workers or claiming GPU Placement Groups, `distrops` compiles and audits the raw YAML manifest through a four-stage static pipeline on the driver:

```mermaid
flowchart LR
    YAML["Raw YAML Manifest"] --> PLUG["1. load_plugins()"]
    PLUG --> MODE["2. Mode Guardrail Check\n(assert_no_search_spaces / hpo_bounds)"]
    MODE --> DAG["3. validate_pipeline_dag()\n(Static TypedDict & Signature Audit)"]
    DAG --> EXEC["4. Dispatch\n(train: resolve_config_targets | hpo: extract_search_spaces)"]
```

---

## 2. Dynamic Plugin Hydration (`src/distrops/plugin/plugin.py`)

`load_plugins(plugin_paths)` supports two loading strategies and runs identically on **both** the driver and every remote `_execute_isolated_stage` worker:

1. **Module Dot-Path (`_load_from_module_name`):** Invokes for installed packages or modules on `PYTHONPATH`.

2. **File-Path Hydration (`_load_from_file_path`):**

    * Resolves absolute file_path and assigns a deterministic module name: `distrops_plugin_<stem>`

    * Skips re-execution if `module_name` is already present in `sys.modules`

    * Loads the module and registers it with **`ray.cloudpickle.register_pickle_by_value(module)`**, ensuring custom classes and functions serialize by value across multi-node clusters without requiring shared NFS mounts.

---

## 3. Recursive Target & Partial Resolution (`config_utils.py`)

`resolve_config_targets(node)` performs a **post-order (bottom-up) traversal** across nested dictionaries, lists, and tuples in the configuration yaml file:

1. **Recurse First:** Resolves all child entries before evaluating the current dictionary so nested `_target_` objects become concrete Python instances passed as keyword arguments into parent `_target_` constructors.

2. **Symbol Lookup (`_resolve_target_callable`):**

    * If `_registry_` is specified on the dictionary, resolves `_target_` via `registry.get(target_str, registry_name)`.

    * Otherwise, splits `target_str.rsplit(".", 1)` and dynamically imports the attribute via `importlib.import_module`.

3. **Evaluation Mode (`_partial_`):**

    * **`_partial_: false` (default):** Invokes `target_obj(**kwargs)` immediately and returns the instantiated object.
    
    * **`_partial_: true`:** Returns `functools.partial(target_obj, **kwargs)` so runtime dependencies (e.g., `model.parameters()` for optimizers or `opt` for learning rate schedulers) can be injected inside the task.

---

## 4. Search Space AST Extraction & Trial Injection (`hpo_orchestrator.py` / `config_utils.py`)

To support hyperparameter tuning at arbitrary nesting depth across multiple stages without forcing a flat configuration schema, `distrops` uses dot-path AST rewriting:

### Extraction (`extract_search_spaces(config)`)

Traverses the manifest recursively. Whenever a dictionary contains `_search_space_: true`:

* Strips the `_search_space_` meta-key.

* Resolves the distribution constructor (`_target_`, e.g., `ray.tune.loguniform`) with its arguments to produce a Ray Tune domain object.

* Records the domain object in `param_space` keyed by its canonical dot-path (for example, `"workflows.1.params.optimizer.lr"`).

### Per-Trial Reconstruction (`_apply_sampled_params(base_config, sampled_params)`)
Inside `_run_hpo_trial(sampled_params, base_config)`:

1. Deep-copies base_config.

2. Splits each dot-path key (`"workflows.1.params.optimizer.lr"`) into segments (`["workflows", 1, "params", "optimizer", "lr"]`), converting integer indices for `list` nodes and string keys for `dict` nodes.

3. Replaces the `_search_space_` dictionary leaf with the concrete value sampled by specified library, example Ray Tune (`OptunaSearch`), producing a fully concrete config tree for `PipelineOrchestrator`.

---

## 5. Static `TypedDict` DAG Validator (`src/distrops/validation/dag_validator.py`)

`validate_pipeline_dag(config)` verifies pipeline integrity without executing task bodies:

1. **Mode Enforcement:**

    * `assert_no_search_spaces(config)` runs in `distrops train`, recursively scanning for `_search_space_: true` and raising `PipelineValidationError` with the offending dot-path if found.
    
2. **Simulated State Propagation:**
    * Seeds `available_keys = set(config.keys())`.

    * Iterates sequentially over `workflows`:

        * Resolves the stage callable (`registry.get(name, step_registry)` or import dot-path) and inspects `inspect.signature(callable_obj.__call__)`.

        * Verifies every parameter **without a default value** (excluding `self`, `*args`, `**kwargs`, and runtime-injected `metrics_queue`) exists in `available_keys | set(step_params.keys())`. Raises `PipelineValidationError` if any required argument is unsatisfied.

        * Dry-runs `_target_` / `_partial_` signature compatibility for all nested parameter dictionaries (`_validate_nested_targets`).
        
        * Reads `typing.get_type_hints(callable_obj.__call__).get("return")`—if it is a `TypedDict` (`hasattr(ret_type, "__required_keys__")`), adds `ret_type.__required_keys__ | ret_type.__optional_keys__` into `available_keys` for downstream stages.
