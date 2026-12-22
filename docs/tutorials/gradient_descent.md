# Gradient Descent Training Task (`gradient_descent`)

!!!abstract
    **Task Name:** `gradient_descent`

    **Registry Name:** `tasks`

    **Class:** `distrops.task.gradient_descent_task.GradientDescentTask`


`gradient_descent` task executes single-node or distributed training and validation for **classification** across text (NLP transformers), vision (CNNs/ViTs), audio, and dense tabular feature tensors. The task natively handles dynamic binding of learning rate scheduler and optimizers, per-epoch evaluation metrics telemetry, and best-checkpoint persistence automatically.

`gradient_descent` task is tested to work successfully as a downstream task to `prepare_huggingface_data` task which feeds it the data. 
The data ingested to `gradient_descent` task can be of the format where batches have `input_ids` and `labels` as keys for sequence models particularly NLP and `x` and `y` as input and output for vision and other models. So far as the data presents this interface, `gradient_descent` task will support it out-of-the-box without need for any adaptation to the task component.


---

## Input Parameters (`params`)

| Parameter | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `train_data_path` | `str` | Yes | — | Absolute local path or cloud URI (`s3://...`, `gs://...`) to the training data. Can be omitted in YAML and automatically injected from upstream task such as `prepare_huggingface_data` task. |
| `test_data_path` | `str` | Yes | — | Absolute local path or cloud URI (`s3://...`, `gs://...`) to the training data. Can be omitted in YAML and automatically injected from upstream task such as `prepare_huggingface_data` task. |
| `model` | `torch.nn.Module` | Yes | — | Model to train. Can be declared and access in yaml following the docs on Declaraing configuration object (declared via `_target_`). |
| `optimizer` | `Callable` | Yes | — | `_partial_: true` optimizer factory (e.g., `torch.optim.AdamW`) invoked at runtime as `optimizer(model.parameters())`. |
| `loss` | `torch.nn.Module \| None` | No | `None` | Criterion module accepting `(logits, targets)`. Required for tensor-input models (`inputs`/`x`); optional for Hugging Face models that return `.loss` when `labels` are passed. It can be declared and access in yaml following the docs on Declaraing configuration object |
| `scheduler` | `Callable \| None` | No | `None` | `_partial_: true` learning rate scheduler factory. It can be declared and access in yaml following the docs on Declaraing configuration object |
| `checkpoint_dir` | `str` | No | `"./checkpoints"` | Target directory or cloud URI for saving `best_model.pt`. When omitted in YAML, `PipelineOrchestrator` defaults it to `<storage_path>/<experiment_name>/checkpoints` (or `.staging_checkpoints` during `distrops hpo`). |
| `epochs` | `int` | No | `3` | Total number full dataset is pass through the model. |
| `batch_size` | `int` | No | `16` | Number of data samples out of full data that is pass through model at a time. |
| `drop_last` | `bool` | No | `False` | Whether to drop the trailing incomplete batch in each training epoch. |
| `local_shuffle_buffer_size` | `int` | No | `1000` | Row buffer size used for streaming batch shuffling during training. |

---

## Output Contract (`GradientDescentOutput`)

Upon completing all epochs, `gradient_descent` returns a `GradientDescentOutput` `TypedDict` into `pipeline_state`:

| Key | Type | Description |
| :--- | :--- | :--- |
| `checkpoint_point` | `str` | Normalized local path or cloud URI of the weights from the epoch with the lowest `eval_loss`. |
| `eval_loss` | `float` | Lowest mean validation loss achieved across all epochs. |
| `eval_accuracy` | `float` | Validation classification accuracy recorded at the epoch with the lowest `eval_loss`. |

---

## Supported Modalities & Data Schema Contracts

`gradient_descent` routes batches automatically based on the columns / keys present in `train_data_path` and `test_data_path`:

| Modality | Required Parquet Columns | Tensor Shape & Dtype |
| :--- | :--- | :--- |
| **NLP / Sequence Transformers** | `input_ids`, `attention_mask` (optional), `labels` (or `y`) | `int64` token IDs `(B, L)` and class indices `(B,)` |
| **Vision (CNN / ViT)** | `inputs` (or `x`), `labels` (or `y`) | Pre-processed image tensors `(B, C, H, W)` (auto-cast to `float32`) and class indices `(B,)` |
| **Tabular / Dense Embeddings** | `inputs` (or `x`), `labels` (or `y`) | Feature vectors `(B, D)` (auto-cast to `float32`) and class indices `(B,)` | 

### Operational Boundaries & Explicit Constraints

* **Single-Label Classification Only:** Continuous regression, semantic segmentation, and object detection require a dedicated task plugin.
* **No In-Loop Data Augmentation:** `gradient_descent` task does not undertake augmentation hence must be done by an upstream task before ingestion.
* **Loss Resolution Requirement:** If your model does not return an object with a non-null `.loss` attribute (standard PyTorch `nn.Module` models return raw logit tensors), you **must** declare a `loss` (such as `torch.nn.CrossEntropyLoss`), to be used else `gradient_descent` task raises a `ValueError`.

---

## Runtime Execution Mechanics

### 1. Dynamic Step Calculation & Scheduler Binding
When `scheduler` is configured as a `_partial_: true` factory, `gradient_descent` inspects its signature before instantiation:

* Computes `steps_per_epoch = total_samples // batch_size` (if `drop_last=True`) or `math.ceil(total_samples / batch_size)` (if `drop_last=False`), and `max_steps = steps_per_epoch * epochs`.

* If the scheduler requires `num_training_steps` (e.g., `transformers.get_linear_schedule_with_warmup`) or `total_steps` (e.g., `torch.optim.lr_scheduler.OneCycleLR`) **and** that argument was not bound in YAML, `gradient_descent` injects `max_steps` automatically. Explicit values declared in YAML are preserved untouched.


### 2. Per-Epoch Validation, Telemetry & Checkpointing

At the end of every epoch, `gradient_descent` task:

1. Computes sample-weighted mean validation loss and accuracy across `test_data_path`.

2. Serializes model weight state to checkpoint_dir if model is better (support both local filesystems and Cloud URI paths).

3. Emits `{"training_iteration", "eval_loss", "eval_accuracy", "checkpoint_point"}` to `metrics_queue` for live TensorBoard logging and early-stopping evaluation when specified.

---

## Configuration YAML for `gradient_descent` task

=== "NLP Transformer (Hugging Face)"

    ```yaml
    workflows:
      - name: "gradient_descent"
        _registry_: "tasks"
        resources: { cpu: 2, gpu: 0.5 }
        params:
          epochs: 3
          batch_size: 16
          model:
            _target_: "transformers.AutoModelForSequenceClassification.from_pretrained"
            pretrained_model_name_or_path: "microsoft/deberta-v3-small"
            num_labels: 77
          optimizer:
            _target_: "torch.optim.AdamW"
            _partial_: true
            lr: 3.0e-5
          scheduler:
            _target_: "transformers.get_linear_schedule_with_warmup"
            _partial_: true
            num_warmup_steps: 20
    ```

=== "Vision / Tensor Classification (PyTorch)"

    ```yaml
    workflows:
      - name: "gradient_descent"
        _registry_: "tasks"
        resources: { cpu: 4, gpu: 0.5 }
        params:
          train_data_path: "/mnt/shared/vision_data/train.parquet"
          test_data_path: "/mnt/shared/vision_data/test.parquet"
          epochs: 10
          batch_size: 32
          model:
            _target_: "torchvision.models.resnet18"
            num_classes: 10
          optimizer:
            _target_: "torch.optim.AdamW"
            _partial_: true
            lr: 1.0e-3
            weight_decay: 1.0e-4
          loss:
            _target_: "torch.nn.CrossEntropyLoss"
    ```


---

## Next Steps

* [**Declaraing configuration object**](../configuration/declaring_objects.md) — Deep dive into `_target_`, `_partial_`, `_search_space_`.
