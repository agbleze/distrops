# Declaring Entities & Meta-Keys

Rather than restricting you to a rigid set of framework-specific wrappers, `distrops` lets you declare **any Python class, function, factory, or hyperparameter distribution** as well as how they should be treated directly inside YAML using four reserved meta-keys (`_target_`, `_partial_`, `_search_space_`, `_registry_`) and cross-stage interpolation (`${stages.*}`).

---

## Summary of Reserved Meta-Keys

| Meta-Key | Purpose | When It Evaluates |
| :--- | :--- | :--- |
| **`_target_`** | Instantiates a Python class or invokes a factory function via its import dot-path. An important element that enables leveraging existing framework ecosystem | Validated during preflight validation and afterwards immediately during stage execution on the worker. |
| **`_partial_`** | Use to indicate that a callable object has some arguments that are only available at later stage of the execution runtime. Wraps a `_target_` callable in `functools.partial` so runtime arguments can be injected later. | Bound on worker start; invoked inside the task (e.g., `optimizer(model.parameters())`). |
| **`_search_space_`** | Marks a parameter as searchable from a distribution where a single value is selected. Example, hyperparameter distribution (`distrops hpo` only). | Sampled by the specified library / algorithm, example Ray Tune, before each trial starts. |
| **`_registry_`** | Use to specify the registry name from which to look up a registered task or object. | Assess during preflight validation and resolved via `distrops.registry` before execution. |

---

## 1. Declaring / Referencing Standard Objects from existing framework ecosystem (`_target_`)

In scenarious where you want to leverage an existing package (already installed in your environment) to build an object,
_target_ is use to refer to the existing package, module, class, or function you want to use.

Any configuration block containing **`_target_`** is recursively resolved bottom-up: nested `_target_` blocks are instantiated first and passed as keyword arguments into their parent `_target_`.

### Example: Hugging Face Pretrained Model & Cross-Entropy Loss

```yaml
params:
  model:
    _target_: "transformers.AutoModelForSequenceClassification.from_pretrained"
    pretrained_model_name_or_path: "microsoft/deberta-v3-small"
    num_labels: 77

  loss:
    _target_: "torch.nn.CrossEntropyLoss"
    label_smoothing: 0.1
```

### How It Resolves in Python
`distrops` imports `transformers.AutoModelForSequenceClassification.from_pretrained` and invokes it with `pretrained_model_name_or_path="microsoft/deberta-v3-small"` and `num_labels=77`, passing the resulting `nn.Module` directly into your task's `model` parameter.

---

## 2. Declaring Late-Bound Factories (`_partial_: true`)

Some callable Python objects **cannot be instantiated purely from static YAML** because they depend on some arguments that are runtime objects created inside the task. 

!!! note "Example cases of using `_partial_: true`"
    PyTorch optimizer object requires argument which is not available in initial stage for configuration declaration but later during the execution of train task as `model.parameters()`. Hence optimizer is declare as partial in the configuration with `_partial_: true` 
    

    learning rate scheduler: requires optimizer argument which is not available at the time of declaration hence needs to be declared with `_partial_: true`.

Adding **`_partial_: true`** instructs `distrops` to return a `functools.partial` callable instead of invoking `_target_` immediately.

### Example: Optimizer & Learning Rate Scheduler

```yaml
params:
  optimizer:
    _target_: "torch.optim.AdamW"
    _partial_: true
    lr: 3.0e-5
    weight_decay: 0.01

  scheduler:
    _target_: "transformers.get_linear_schedule_with_warmup"
    _partial_: true
    num_warmup_steps: 50
```

### How It Resolves Inside `GradientDescentTask`
1. `optimizer` arrives as `functools.partial(torch.optim.AdamW, lr=3e-5, weight_decay=0.01)`.
2. Inside the task, `opt = optimizer(model.parameters())` supplies the missing `params` argument at runtime.
3. For step-aware schedulers like `get_linear_schedule_with_warmup`, if `num_training_steps` is omitted in YAML, `GradientDescentTask` inspects the signature and automatically injects `num_training_steps = steps_per_epoch * epochs` (while preserving any explicit value you set in YAML).

---

## 3. Declaring Hyperparameter Search Spaces (`_search_space_: true`)

To optimize any parameter during **`distrops hpo`**, replace its static value with configuration block that resolves to the single value and marked with **`_search_space_: true`**. Example of that will be Ray Tune distribution block. 

!!! note "Defining the Hyperparameter value sampling block in configuration"

    The key name(s) / configuration field name(s) use to specify the distribution to sample from among others should reflect the signature of function, class or module define for hyperparameter value sampling. 
    
    Example, when `_target_: ray.tune.choice` is specify as sampling algorithm then `categories` key / field name is use in the configuration to define the values to sample from because it reflects the argument signature expected by `ray.tune.choice`.


Because `distrops` extracts `_search_space_` nodes across the entire YAML tree before launching the tuning algorithm, example Ray Tune, you can tune parameters at **any nesting depth**—including task arguments, nested `_target_` constructors, and `_partial_` factories across multiple pipeline stages simultaneously.

### Example: Cross-Stage Hyperparameter Sweep

```yaml
workflows:
  - name: "prepare_huggingface_data"
    _registry_: "tasks"
    params:
      dataset_name: "legacy-datasets/banking77"
      pretrained_model_name_or_path: "microsoft/deberta-v3-small"
      output_dir: "/mnt/shared/processed_data"
      # Stage 0 tunable parameter
      max_length:
        _target_: "ray.tune.choice"
        _search_space_: true
        categories: [64, 128, 256]

  - name: "gradient_descent"
    _registry_: "tasks"
    params:
      # Stage 1 task-level tunable parameter
      batch_size:
        _target_: "ray.tune.choice"
        _search_space_: true
        categories: [8, 16, 32]
      optimizer:
        _target_: "torch.optim.AdamW"
        _partial_: true
        # Nested inside a _partial_ factory
        lr:
          _target_: "ray.tune.loguniform"
          _search_space_: true
          lower: 1.0e-5
          upper: 5.0e-4
```

!!! warning "Single-Run Validation (`distrops train`)"
    `distrops train` strictly rejects configurations containing `_search_space_: true` with a `PipelineValidationError` pointing to the exact dot-path. Always use concrete values when running `distrops train`.

---

## 4. Declaring and Referencing Existing Tasks & Custom Objects (`_registry_`)

Each entry in `workflows:` represents a task at a pipeline stage. You can reference a task or object by specifying the registered name (`- name`) and registry name (`_registry_`) to fetch it from or directly via its Python import dot-path. Both of this can be your own custom registered task, own package you develop and install locally or even just a python file you
wrote your custom objects in and declared in plugins.

=== "Using a Registered Name (`_registry_`)"

    ```yaml
    workflows:
      - name: "gradient_descent"
        _registry_: "tasks"
        resources:
          cpu: 2
          gpu: 0.5
        params:
          epochs: 3
    ```

=== "Using a Direct Python Dot-Path"

    ```yaml
    workflows:
      - name: "my_project.tasks.CustomEvaluationTask"
        resources:
          cpu: 2
          gpu: 0.0
        params:
          split: "validation"
    ```


!!! info 
    From the configuration above, `gradient_descent` is one of the available builtin tasks 
    in `distrops` and the registry name from which it will be search and fetch is "tasks" marked by `_registry_`. If the task is not marked with `_registry_`, then it will default to searching in `workflows` registry as define by the parent meta-key `workflows` in this case .

    The workflow task can also be your own custom module installed in your environment in which case you reference its import-path as shown with `- name: my_project.tasks.CustomEvaluationTask` example.
---


## 5. Piping Outputs Between Stages

Linkage and interdependency in multi-stage workflow is established by contracts and interfaces where the output of a task becomes an input to the next downstream task. Because everything resolves a python object the arguments of a current stage are being passed as outputs from upstream tasks. The expected contract between stages are validated before actual execution by inspect both the callable objects signatures and return hints. To achieve this, callable objects that do return values are annotated with strongly typed dictionary outputs (`TypedDict`) and return type hint.

When a task's input params are expected from upstream tasks, you are not expected to declare those inputs to be provided by the upstream task in the configuration of the task. Preflight validation respects that they are provided in the configuration because an upstream task will pass them after executing.

### Example: Wiring Data Preprocessing (Stage 0) into Training (Stage 1)

```yaml
workflows:
  - name: "prepare_huggingface_data"
    _registry_: "tasks"
    params:
      dataset_name: "legacy-datasets/banking77"
      pretrained_model_name_or_path: "microsoft/deberta-v3-small"
      max_length: 128
      output_dir: "/mnt/shared/processed_data"
      max_samples: 10

  - name: "gradient_descent"
    _registry_: "tasks"
    params:
      # train_data_path and test_data_path are automatically populated from Stage 0's DataPrepOutput TypedDict
      
      pretrained_model_name_or_path: "microsoft/deberta-v3-small"
      num_labels: 77
      epochs: 3
      model:
        ...
      loss: ...
```

!!! info "Example of how tasks interdependence is establish with automatic Input-Output Piping"
    From the configuration snippet above, `prepare_huggingface_data` and `gradient_descent` are builtin standard tasks in `distrops` hence have been tested to respect interface contracts that 
    enable them to be swap into the workflow together.

    `prepare_huggingface_data` task outputs a dictionary with `train_data_path` and `test_data_path` referencing the path to the preprocessed data.

    `gradient_descent` task requires `train_data_path` and `test_data_path` among other input parameters.

    Because  `prepare_huggingface_data` and `gradient_descent` tasks are declare right after each other, `train_data_path` and `test_data_path` output from `prepare_huggingface_data` are directly passed as input parameters to `gradient_descent` task hence these parameters are not declared in the configuration of `gradient_descent` task.

    Also note that, the piping of large binary objects is define by Pass-By-Reference across stages. Hence, 
    the actual data is not passed but the file location where it lies. 
    This is the defining principle of how high flexibility and workflow composability is attain by design in `distrops`.



### Compile-Time Contract Checking
Before allocating any cluster resources, `validate_pipeline_dag()` inspects Stage 0's return type annotation (`DataPrepOutput`) and verifies that `train_data_path` and `test_data_path` exist in that `TypedDict`—catching broken wiring before a single Ray worker starts. This defines preflight validation which is done for the complete workflow and all other objects declared in the configuration.

---

## Next Steps

* [**Resource & Placement Sizing**](dynamic_resource.md) — Learn how `trial_cpu`/`trial_gpu` budgets govern concurrent HPO trials and stage resource allocations.
* [**Build Your First Plugin**](../how_to/how_to_register_plugin.md) — Register your own custom PyTorch models, losses, and tasks with `@registry.register`.