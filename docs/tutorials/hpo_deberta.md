# Distributed Hyperparameter Optimization (`distrops hpo`)

`distrops hpo` promotes a declarative multi-stage workflow into an asynchronous, cluster-wide hyperparameter sweep. Instead of wrapping model code in trial loops, you annotate any leaf node in your YAML manifest with `_search_space_: true` and define trial budgets under `hpo_bounds` for a Hyperparameter Optimization (HPO) experiment .

In this tutorial, we will promote the two-stage `DeBERTa-v3-small` fine-tuning pipeline from [**Fine-Tuning DeBERTa with `distrops`**](train_deberta.md) into a parallel, asynchronous hyperparameter optimization sweep using `distrops hpo`.


We will configure:

1. **Bayesian Hyperparameter Sampling (`OptunaSearch`):** Simultaneously optimizing learning rate (`lr`), batch size (`batch_size`), and weight decay (`weight_decay`) nested inside `_partial_` optimizer factories and task parameters.

2. **Asynchronous Early Stopping (`ASHAScheduler`):** Terminating underperforming trials after Epoch 1 so GPU slices are recycled immediately to promising configurations.

3. **Fractional GPU Packing (`trial_gpu: 0.5`):** Running multiple trials concurrently inside isolated Placement Groups on a single physical GPU.

4. **Bounded Disk Storage (`keep_best_trial_only: true`):** Pruning suboptimal trial model checkpoints immediately upon trial completion while preserving TensorBoard scalar curves across every trial. 

---

## Execution Architecture & Concurrency Invariants

During an HPO sweep, `distrops` enforces strict isolation of trial execution if resource permits concurrent execution, with shared task among trials being idempotent. In this tutorial, the workflow will use `prepare_huggingface_data` task and `gradient_descent` task.  `prepare_huggingface_data` task runs the same deterministic data access and preprocessing hence a shared task between different trial execution. Thus, it is run only once as a stage by one of the trials and other trials uses its output and skip duplicate execution.  


When `distrops hpo` executes a multi-trial sweep, `distrops` coordinates three distinct layers across the cluster:

* **Zero-GPU Trial Coordinators:** Each sampled configuration runs inside its own Placement Group with specified reserved resource (Example `trial_cpu: 4, trial_gpu: 0.5`) managed by a lightweight `1.0 CPU` and `0.0 GPU` coordinator.


* **Cluster-Wide Detached Shared Singleton:** When multiple concurrent trials reach Stage 0 (`prepare_huggingface_data`) simultaneously, they synchronize through a deterministic detached actor. Trial 1 tokenizes the dataset once while concurrent trials block and hit the pre-built cache—eliminating duplicate downloads and disk write collisions.


* **Live Metric Streaming & Checkpoint Hand-Off:** After every training epoch, `GradientDescentTask` reports `eval_loss`, `eval_accuracy`, and `checkpoint_point`, allowing `ASHAScheduler` to make real-time pruning decisions mid-run.

---

## Declare the HPO Specification / Manifest (`deberta_hpo.yml`)

The manifest below tunes `gradient_descent` task at stage 1 level aiming to optimize direct arguments to the task, and subarguments to the arguments while packing two concurrent trials per physical GPU (`trial_gpu: 0.5`).

(`batch_size`) and nested `_partial_` factory (`lr`, `weight_decay`) hyperparameters across a two-stage `DeBERTa-v3-small` pipeline while packing two concurrent trials per physical GPU (`trial_gpu: 0.5`).



Create **`/tmp/deberta_tutorial/deberta_hpo.yml`**:

=== "Full Manifest (`deberta_hpo.yml`)"
    ```yaml
        infrastructure:
          storage_path: "/tmp/deberta_tutorial/ray_results"
          experiment_name: "deberta_banking77_hpo"
          trial_cpu: 4
          trial_gpu: 0.5

        hpo_bounds:
          metric: "eval_loss"
          mode: "min"
          num_samples: 8
          max_concurrent_trials: 2
          keep_best_trial_only: true

          search_alg:
            _target_: "ray.tune.search.optuna.OptunaSearch"
            metric: "eval_loss"
            mode: "min"

          scheduler:
            _target_: "ray.tune.schedulers.ASHAScheduler"
            time_attr: "training_iteration"
            max_t: 4
            grace_period: 1
            reduction_factor: 2

        workflows:
          - name: "prepare_huggingface_data"
            _registry_: "tasks"
            resources:
              cpu: 4
              gpu: 0.0
            params:
              dataset_name: "legacy-datasets/banking77"
              pretrained_model_name_or_path: "microsoft/deberta-v3-small"
              output_dir: "/tmp/deberta_tutorial/processed_banking77"
              max_length: 128
              max_samples: 1000

          - name: "gradient_descent"
            _registry_: "tasks"
            resources:
              cpu: 2
              gpu: 0.5
            params:
              epochs: 4
              batch_size:
                _target_: "ray.tune.choice"
                _search_space_: true
                categories: [8, 16, 32]
              model:
                _target_: "transformers.AutoModelForSequenceClassification.from_pretrained"
                pretrained_model_name_or_path: "microsoft/deberta-v3-small"
                num_labels: 77
              optimizer:
                _target_: "torch.optim.AdamW"
                _partial_: true
                lr:
                  _target_: "ray.tune.loguniform"
                  _search_space_: true
                  lower: 1.0e-5
                  upper: 1.0e-4
                weight_decay:
                  _target_: "ray.tune.uniform"
                  _search_space_: true
                  lower: 0.0
                  upper: 0.1
              scheduler:
                _target_: "transformers.get_linear_schedule_with_warmup"
                _partial_: true
                num_warmup_steps: 20
    ```
---

!!!tip " Key HPO mechanics demonstrated from configuration"

    ### 1. Recursive Search Space Extraction & Injection

    Notice that `lr` and `weight_decay` live inside `optimizer` (`_partial_: true`), while `batch_size` sits at the task parameter level. `distrops` traverses the entire `workflows` tree, 
    recursively extracts all `_search_space_: true` nodes into param_space and injects sampled values back into each trial's config tree prior to execution. Inside each trial, `PipelineOrchestrator` resolves `_target_` and `_partial_` objects using the concrete config tree before execution.


    ### 2. Dynamic Step Recalculation Under Variable Batch Sizes 
    When `batch_size` is part of `_search_space_` and `batch_size: 8` vs. `batch_size: 32` is sampled as example, `GradientDescentTask` recomputes `max_steps = steps_per_epoch * epochs` dynamically per trial and injects `num_training_steps` into step-aware schedulers (`get_linear_schedule_with_warmup`) unless explicitly overridden in YAML.


    ### 3. Two-Tier Checkpoint Lifecycle (`keep_best_trial_only`)

    * **Ephemeral Staging:** Each trial writes its best checkpoint temporarily to an isolated staging directory (`<storage_path>/<experiment_name>/.staging_checkpoints/_<run_id>`), hands it to `Checkpoint.from_directory()`, and immediately deletes the staging directory.

    * **Sweep-Level Pruning:** When `keep_best_trial_only: true`, 

    `BestTrialOnlyCheckpointCallback` monitors `on_trial_complete` across the sweep and deletes `checkpoint_*` directories from suboptimal or early-stopped trials—leaving **only 1 global best `best_model.pt`** on disk while preserving small file sizes such as `progress.csv`, `params.json`, and TensorBoard `events*` files for every trial.

---

## Launch the Asynchronous Sweep

Launch the sweep in terminal:

    distrops hpo --config_path /tmp/deberta_tutorial/deberta_hpo.yml


Upon completion, `distrops` prints the winning trial's scalar summary and exact checkpoint location. Example is provided below and your exact results will be different

    Best eval_loss: 0.4182
    Best Metrics Summary: {'training_iteration': 4, 'eval_loss': 0.4182, 'eval_accuracy': 0.8850, ...}
    Best Checkpoint Path: /tmp/deberta_tutorial/ray_results/deberta_banking77_hpo/_run_hpo_trial_<id>/checkpoint_000003


---

## Compare Trials on TensorBoard

Launch TensorBoard against `storage_path` to inspect parallel coordinate plots, hyperparameter sensitivity, and per-epoch validation curves across all 6 trials:

    tensorboard --logdir /tmp/deberta_tutorial/ray_results --host 0.0.0.0 --port 6006

Open `http://localhost:6006` and switch to the **HPARAMS** tab to compare `(batch_size, lr, weight_decay)` against `ray/tune/eval_loss` and `ray/tune/eval_accuracy`.

---

## Next Steps

* [**Train Classical ML Models**](classical_ml.md) — Apply `distrops` to non-deep-learning tabular workflows (`scikit-learn` / ensemble estimators).
* [**Idempotent Distributed Workflows**](../concepts/idempotent_distributed_workflow.md) — Explore the internal concurrency design of `_DatasetPrepCoordinator` and Ray Placement Groups.