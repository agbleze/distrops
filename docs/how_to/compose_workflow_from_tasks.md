# Composing Multi-Stage Workflow from Tasks

`distrops` orchestrates multi-stage machine learning pipelines—such as data ingestion, preprocessing, model training, and post-training evaluation—as an ordered sequence of isolated process stages (`workflows:`).

If you first want to build your own custom stage tasks, see [**Building & Distributing Plugins**](../how_to/how_to_register_plugin.md).

---

## How stage execution & `pipeline_state` work

When `PipelineOrchestrator.run()` executes a `workflows:` list:

1. **Initial State Hydration:** `pipeline_state` is initialized with the top-level configuration.

2. **Sequential Stage Dispatch:** For each stage `idx`, `PipelineOrchestrator` merges `{**pipeline_state, **stage_params}` into an `execution_context` and dispatches `_execute_isolated_stage` onto a dedicated Ray worker with the stage's declared `resources` (`cpu`, `gpu`).

3. **Automatic Signature Filtering:** `_execute_isolated_stage` inspects the target task's `__call__` signature and passes only the keyword arguments matching its parameters (unless the task accepts `**kwargs`).

4. **State Propagation:** When a stage completes, its output returned (`TypedDict`) is merged directly into `pipeline_state` (and stored under `stage_<idx>_<name>`), making every emitted output immediately available to downstream stages by parameter name —with zero brittle string interpolation templates.

---

## Authoring multi-stage workflow with compile-time contracts

When building a custom execution stage (such as feature engineering, dataset splitting, or post-training evaluation), `distrops` enforces **compile-time interface contracts** between stages through shared `pipeline_state` keys:

1. **Declare a `TypedDict` Return Type:** Annotate your task's `__call__` method with a `TypedDict` subclass listing every output key emitted into `pipeline_state` (for example, `train_data_path` and `test_data_path`).

2. **Automatic Downstream Injection:** `PipelineOrchestrator` merges each stage's output into `pipeline_state` and binds matching parameter names directly into downstream tasks' `__call__` signatures.

3. **Preflight Graph Verification:** Before allocating cluster resources, `validate_pipeline_dag()` verifies that every required parameter of every downstream stage is satisfied either by YAML `params:` or by an upstream stage's output. If a required key is missing, `distrops` aborts immediately with a `PipelineValidationError`.


### Example: Composing a custom preprocessing task for distrops's builtin `GradientDescentTask` task

#### 1. Define the Upstream Stage Task (`plugins/feature_pipeline.py`)

!!! tip
    Notice how `__call__` of `StandardizeTabularTask` is annotated with `FeatureStageOutput` which is a `TypedDict` subclass listing the exact output (train_data_path and test_data_path) as keys emitted into gradient_descent task as input parameters.
!!! example
    ```python
        from typing import TypedDict
        import pandas as pd
        from distrops.utils.uri_utils import join_uri, normalize_uri


        class FeatureStageOutput(TypedDict):
            train_data_path: str
            test_data_path: str


        class StandardizeTabularTask:
            """Computes z-score normalization on training splits and applies statistics to test splits."""

            def __call__(
                self,
                raw_train_uri: str,
                raw_test_uri: str,
                output_dir: str,
                epsilon: float = 1e-8,
            ) -> FeatureStageOutput:
                train_df = pd.read_parquet(normalize_uri(raw_train_uri))
                test_df = pd.read_parquet(normalize_uri(raw_test_uri))

                feature_cols = [c for c in train_df.columns if c != "y"]
                means = train_df[feature_cols].mean()
                stds = train_df[feature_cols].std().replace(0.0, 1.0) + epsilon

                train_df[feature_cols] = (train_df[feature_cols] - means) / stds
                test_df[feature_cols] = (test_df[feature_cols] - means) / stds

                out_base = normalize_uri(output_dir)
                train_out = join_uri(out_base, "train_norm.parquet")
                test_out = join_uri(out_base, "test_norm.parquet")

                train_df.to_parquet(train_out, index=False)
                test_df.to_parquet(test_out, index=False)

                return {"train_data_path": train_out,
                        "test_data_path": test_out,
                        }
    ```
*(See [Building & Distributing Plugins](../how_to/how_to_register_plugin.md) for registering this task with `@registry.register` or loading it via `distrops_plugin_*`.)*

#### 2. Chain Both Stages in Configuration YAML

To wire plugins into a multi-stage configuration, declare their paths under `plugins:` at the top of your YAML manifest.

!!! tip
    Notice that Stage 1 (`gradient_descent`) **omits** `train_data_path` and `test_data_path` from its `params:` block. `PipelineOrchestrator` automatically injects them from Stage 0's `FeatureStageOutput` as input parameters to Stage 1 (`gradient_descent`). More importantly, stage's param takes precedence over the exact same one injected hence declaring `train_data_path` and `test_data_path` in `params` block of `gradient_descent` would have override those inject from `StandardizeTabularTask`.

!!! example
    ```yaml
        plugins:
            - "./plugins/feature_pipeline.py"

        infrastructure:
            storage_path: "/mnt/shared/ray_results"
            experiment_name: "two_stage_tabular_pipeline"
            trial_cpu: 4
            trial_gpu: 0.5

        workflows:
        # Stage 0: CPU-only preprocessing emitting {train_data_path, test_data_path}
            - name: "distrops_plugin_feature_pipeline.StandardizeTabularTask"
            resources:
                cpu: 4
                gpu: 0.0
            params:
                raw_train_uri: "/mnt/shared/data/raw_train.parquet"
                raw_test_uri: "/mnt/shared/data/raw_test.parquet"
                output_dir: "/mnt/shared/data/processed"

        # Stage 1: GPU training consuming train_data_path & test_data_path from pipeline_state
            - name: "gradient_descent"
                _registry_: "tasks"
                resources:
                    cpu: 2
                    gpu: 0.5
                params:
                    epochs: 5
                    batch_size: 32
                    model:
                        _target_: "torch.nn.Linear"
                        in_features: 4
                        out_features: 2
                    optimizer:
                        _target_: "torch.optim.AdamW"
                        _partial_: true
                        lr: 1.0e-3
                    loss:
                        _target_: "torch.nn.CrossEntropyLoss"
    ```
---

## Compile-Time Graph Validation (`validate_pipeline_dag`)

Before claiming cluster resources, `validate_pipeline_dag()` simulates the entire `workflows:` chain statically on the driver:

* **Produces vs. Requires:** Tracks all keys produced by upstream `TypedDict` return annotations (`DataPrepOutput`, `FeatureStageOutput`, etc.).

* **Fail-Fast Guarantee:** is attain through **Preflight Graph Verification**. If a downstream stage such as `gradient_descent` task requires an argument (like `train_data_path`) that is neither declared in its YAML `params:` nor emitted by any upstream stage's output such as `StandardizeTabularTask`, `distrops` raises a `PipelineValidationError` immediately before starting Ray workers.

* **Explicit Override Precedence:** Any parameter explicitly declared in a downstream stage's `params:` block overrides `pipeline_state` values of the same name.


---

## Production Packaging Best Practices

* **Keep Stage Tasks Idempotent:** Because Hyperparameter Optimization (HPO) sweeps may evaluate dozens of hyperparameter configurations against the same upstream preprocessing stage, use deterministic output paths or singleton actors (see [Idempotent Distributed Workflows](../concepts/idempotent_distributed_workflow.md)) to prevent concurrent write collisions and duplicate execution.
