
# Tutorial: Fine-Tuning DeBERTa with `distrops`

In this tutorial, you will build and execute a production-grade, two-stage NLP fine-tuning pipeline using `distrops train`. 

The workflow will be composed using only standard builtin tasks in distrops without developing any custom tasks here. The distrops tasks to use are `prepare_huggingface_data` and 
`gradient_descent` for stage 0 and stage 1 of the DAG respectively.

You will configure:

1. **`prepare_huggingface_data` task in Stage 0:** Is a data access and preprocessing task with CPU-bound tokenization that will be use to downloads `legacy-datasets/banking77`, tokenizes text with `microsoft/deberta-v3-small`, and atomically writes `train.parquet` and `test.parquet` to storage via a deterministic idempotent singleton coordinator. 

2. **`gradient_descent` task in Stage 1:** runs a machine learning training based on deep learning gradient descent. It handles the composition of the building blocks to produce the right mechanism for successful training internally. Using GPU-accelerated training, this stage automatically receives `train_data_path` and `test_data_path` from Stage 0 `prepare_huggingface_data` task, streams batches, train, optimize and save best model. We will fine-tune `DeBERTa-v3-small` with `AdamW` and a linear warmup learning rate schedule and persists `best_model.pt`.

---

## Prerequisites

* `distrops` installed (`pip install "distrops[dashboard]"` to include TensorBoard).

* A CUDA-enabled GPU with at least **4 GB VRAM** (or set `gpu: 0.0` and `max_samples: 200` for a fast CPU smoke test).

* A shared, absolute storage directory or cloud object storage (e.g., `/tmp/deberta_tutorial` or `/mnt/shared/deberta_tutorial`).

---

## Step 1: Understand the Two-Stage Pipeline Architecture

`distrops` allows and encorages isolating workflows into individual tasks based on logic boundary and resource types.

In this workflow, data access and preprocessing is separated from training and other stages as the logic boundary, as well as resource type with CPU based process isolated from GPU dominante task. Rather than running tokenization inside the GPU training loop—which leaves expensive GPU cores idle during CPU-bound text processing — we use `distrops` to separate the workflow into two resource-isolated stages, each into its own Ray worker process.


* **CPU-Bound Tokenization (`cpu: 4, gpu: 0.0`):** Runs without holding expensive GPU memory idle during training to preprocess and tokenizes batches. Preprocess data is readily available for continuous GPU usage for training.

* **Zero-Boilerplate State Wiring:** Upstream-downstream tasks input-output interdependence is builtin by design and glue code is not needed for that.

* **Idempotent Caching:** If you re-run `distrops train` with the same `output_dir` and `max_samples`, Stage 0 detects the existing dataset splits and skips redundant tokenization immediately.

---

## Step 2: Declare the Training Manifest (`deberta_train.yml`)

Create **`/tmp/deberta_tutorial/deberta_train.yml`**:
``` yaml
    infrastructure:
      storage_path: "/tmp/deberta_tutorial/ray_results"
      experiment_name: "deberta_banking77_baseline"
      trial_cpu: 4
      trial_gpu: 0.5

    workflows:
      # Stage 0: Idempotent Hugging Face dataset tokenization (CPU worker)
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
          max_samples: 1000  # Omit or set to null to tokenize the full 10,003-row dataset

      # Stage 1: Distributed PyTorch fine-tuning (GPU worker)
      # Notice `train_data_path` and `test_data_path` are omitted here—they are
      # injected automatically from Stage 0's DataPrepOutput via pipeline_state.
      - name: "gradient_descent"
        _registry_: "tasks"
        resources:
          cpu: 2
          gpu: 0.5
        params:
          epochs: 3
          batch_size: 16
          drop_last: false
          local_shuffle_buffer_size: 1000
          model:
            _target_: "transformers.AutoModelForSequenceClassification.from_pretrained"
            pretrained_model_name_or_path: "microsoft/deberta-v3-small"
            num_labels: 77
          optimizer:
            _target_: "torch.optim.AdamW"
            _partial_: true
            lr: 3.0e-5
            weight_decay: 0.01
          scheduler:
            _target_: "transformers.get_linear_schedule_with_warmup"
            _partial_: true
            num_warmup_steps: 20
```

!!!tip " Key Configuration Highlights"
    * **Automatic Stage Wiring (`train_data_path` & `test_data_path`):** Notice that Stage 1 omits `train_data_path` and `test_data_path` from `params:`. When Stage 0 completes, it returns a `DataPrepOutput` `TypedDict` containing both paths, which `PipelineOrchestrator` merges into `pipeline_state` and injects automatically into Stage 1's `GradientDescentTask` by parameter name—requiring zero path duplication in YAML.


    * **Native Hugging Face Loss Handling:** Notice that no `loss:` key is declared in Stage 1.Because `AutoModelForSequenceClassification` computes cross-entropy loss internally when `labels` are present in each batch, you do not need to declare a separate `loss:` `_target_`. `GradientDescentTask` reads `outputs.loss` automatically.

    * **Dynamic `num_training_steps` Injection:** `transformers.get_linear_schedule_with_warmup` requires `num_training_steps`. Because `get_linear_schedule_with_warmup` is declared with `_partial_: true` and `num_training_steps` is omitted in YAML, `GradientDescentTask` inspects the scheduler's signature, computes `num_training_steps` directly from dataset (`max_steps = ceil(num_samples / batch_size) * epochs`) and passes it automatically to the scheduler.

---

## Step 3: Validate & Launch the Training Pipeline

Launch the single-run training pipeline from your terminal:

    distrops train --config_path /tmp/deberta_tutorial/deberta_train.yml

### Execution Lifecycle

1. **Preflight Graph Validation:** `validate_pipeline_dag()` verifies that `prepare_huggingface_data` promises to return and satisfies `gradient_descent`'s required but omitted`train_data_path` and `test_data_path` inputs before even starting the workflow

2. **Just-In-Time Resource Allocation:** Only reserves GPU resources after the dependent task is successfully completed and satisfied interface requirement promised to scheduled task.

     **Stage 0 Execution:** Allocates `4 CPU, 0.0 GPU`, tokenizes `legacy-datasets/banking77` into `train.parquet` and `test.parquet`, and frees the CPU worker.

    **Stage 1 Execution:** Allocates `2 CPU, 0.5 GPU` to `gradient_descent` task and undertake **Checkpoint Persistence:** - whenever `eval_loss` improves at the end of an epoch, `GradientDescentTask` writes `best_model.pt` to `/tmp/deberta_tutorial/ray_results/deberta_banking77_baseline/checkpoints/_<run_id>/best_model.pt`. 

---

## Step 4: Monitor Scalar Curves in TensorBoard

Launch TensorBoard pointing at your `storage_path` to inspect validation loss and accuracy across epochs:

    tensorboard --logdir /tmp/deberta_tutorial/ray_results --host 0.0.0.0 --port 6006

Open **`http://localhost:6006`** to inspect validation loss and accuracy across epochs.


## Step 4: Load the Fine-Tuned Checkpoint for Inference

Once training completes, load the saved checkpoint for inference. This can be done using the standard inference pipeline with the example below for demonstration purpose

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ckpt_path = "/tmp/deberta_banking77/ray_results/deberta_v3_banking77_baseline/checkpoints/_<run_id>/best_model.pt"

tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-v3-small")
model = AutoModelForSequenceClassification.from_pretrained(
    "microsoft/deberta-v3-small", num_labels=77
)
model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
model.eval()

inputs = tokenizer("Why was my card declined at the ATM?", return_tensors="pt")
with torch.no_grad():
    predicted_class = model(**inputs).logits.argmax(dim=-1).item()
print(f"Predicted intent ID: {predicted_class}")
```

---

## Next Steps

* [**Distributed Hyperparameter Optimization**](../tutorials/hpo_deberta.md) — Promote this exact `DeBERTa` pipeline into an asynchronous Optuna + ASHA hyperparameter sweep with live checkpoint pruning.
* [**Idempotent Distributed Workflows**](../tutorials/hf_llm_data_preprocess.md) — Learn how `prepare_huggingface_data` task prevents concurrent HPO trials from duplicating data preprocessing (Stage 0 tokenization).