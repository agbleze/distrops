# Defining Stage Interface Contracts

`distrops` composes multi-stage workflows without brittle string interpolation templates (`${stages.0.*}`). Instead, stages declare explicit **interface contracts** using Python's `TypedDict` and standard `__call__` parameter signatures and by this, enable smooth and implicit wiring of independent tasks without requiring explicit declaration of upstream task output as input in downstream task's `params` in configuration. Because the output of upstream task is fed directly to match input of downstream, the output data format is expected to be one that can be unpacked to match it hence Python's `TypedDict` is preferred.

An upstream task that does not return any output and returns `None` for that matter does not feed the downstream task with input. It is also possible to just directly declare the paths that an upstream task persisted its result to in the configuration of the downstream task if the upstream task does not return the values, though this is not encouraged.

---

## How Stage Wiring & Static Verification Work

```mermaid
flowchart TB
    subgraph Stage0["Stage 0: Producer Task (e.g., prepare_huggingface_data)"]
        direction TB
        S0_CALL["__call__(...) -> DataPrepOutput\nTypedDict: {train_data_path, test_data_path}"]:::worker
    end

    STATE["pipeline_state (Accumulated Context)\nMerges upstream TypedDict output keys"]:::actor

    subgraph Stage1["Stage 1: Consumer Task (e.g., gradient_descent)"]
        direction TB
        YAML1["YAML params:\n{epochs, batch_size, model, optimizer}"]:::storage
        BIND["Signature Parameter Binding\npipeline_state | YAML params (YAML overrides)"]:::control
        S1_CALL["__call__(train_data_path, test_data_path,\nmodel, optimizer, epochs, ...)"]:::worker

        YAML1 --> BIND --> S1_CALL
    end

    S0_CALL -->|"Emits TypedDict"| STATE
    STATE -->|"Injects matching keys"| BIND
```


1. **Producer Contract (`TypedDict` Return Type):** Each task class annotates its `__call__` method with a `TypedDict` subclass listing the exact keys emitted upon completion.

2. **State Propagation:** At runtime, `PipelineOrchestrator` merges each stage's output into `pipeline_state` and binds matching keys directly into downstream tasks' `__call__` arguments by parameter name.

3. **Pre-Flight Graph Audit:** Before starting the workflow and claiming cluster resources, `distrops` statically walks `workflows:` from Stage `0` to `N` and verifies that every required parameter of every stage is satisfied either by configuration `params:` or by an upstream stage's output — raising a `PipelineValidationError` immediately if any required key is missing.

---

## Built-In Stage Contracts

| Built-In Task | Task Name in Registry | Registry Name | Required Inputs | Emitted `TypedDict` Keys |
| :--- | :--- | :--- | :--- | :--- |
| `HuggingFaceDataWorkflow` | `prepare_huggingface_data` | `tasks` | `dataset_name`, `pretrained_model_name_or_path`, `output_dir` | `train_data_path: str`, `test_data_path: str` (`DataPrepOutput`) |
| `GradientDescentTask` | `gradient_descent` | `tasks` | `train_data_path`, `test_data_path`, `model`, `optimizer` | `checkpoint_point: str`, `eval_loss: float`, `eval_accuracy: float` (`GradientDescentOutput`) |

---

## Authoring Custom Stage Contracts

The example below show how to define a task with return type annotation that can be inspected and validated as well as feed to a downstream task. 
We simply define the output schema and annotate the callable magic method of the task with it.

```python
from typing import TypedDict


class SplitStageOutput(TypedDict):
    train_data_path: str
    test_data_path: str


class CustomDataSplitTask:
    def __call__(self, source_uri: str, output_dir: str) -> SplitStageOutput:
        # Process and write train/test splits to output_dir
        ...
        return {
            "train_data_path": f"{output_dir}/train.parquet",
            "test_data_path": f"{output_dir}/test.parquet",
        }
```

*(See [Composing Multi-Stage Workflows from Tasks](../how_to/compose_workflow_from_tasks.md) for real use case example where FeatureStageOutput is used to annotate StandardizeTabularTask task as an upstream task to gradient_descent downstream task.*) 

### Validation Rules & Precedence

* **YAML Overrides Upstream State:** Any parameter explicitly declared in a stage's YAML `params:` block takes precedence over keys of the same name injected from the output of an upstream task.

* **Default Arguments Are Optional:** Parameters with default values in the callable object pass pre-flight validation even when omitted from both YAML and upstream outputs.

* **Missing Return Annotation:** If a custom task omits a return annotation, downstream stages cannot rely on implicit output keys from it and must declare their inputs explicitly in YAML `params:`.

* **Required vs. Optional `TypedDict` Keys:** Only guaranteed keys (`__required_keys__`) in an upstream task's `TypedDict` return annotation satisfy required (no-default) parameters in downstream stages. If an upstream task defines optional keys, any downstream stage consuming them must declare a default value.
