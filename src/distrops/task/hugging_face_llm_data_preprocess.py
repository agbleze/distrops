import hashlib
import os
import uuid
import posixpath
from pyarrow.fs import FileSystem, FileType
from urllib.parse import urlsplit, urlunsplit

import ray
from datasets import load_dataset
from transformers import AutoTokenizer

from distrops.core.output_type import DataPrepOutput
from distrops.registry.registry import registry




def _normalize_uri(path: str) -> str:
    """Normalizes both local paths and cloud URIs (s3://, gs://) without corrupting '://'."""
    if "://" in path:
        parsed = urlsplit(path)
        norm_path = posixpath.normpath(parsed.path) if parsed.path else ""
        if norm_path == ".":
            norm_path = ""
        return urlunsplit((parsed.scheme, parsed.netloc, norm_path, parsed.query, parsed.fragment))
    return os.path.abspath(path)


def _join_uri(base: str, filename: str) -> str:
    """Joins a base path or URI with a filename, preserving both cloud URI schemes and local paths."""
    normalized_base = _normalize_uri(base)
    if "://" in normalized_base:
        return f"{normalized_base}/{filename}"
    return os.path.join(normalized_base, filename)


def _uri_exists(uri: str) -> bool:
    """Checks file existence across both local filesystems and cloud object stores (S3/GCS)."""
    target = uri if "://" in uri else os.path.abspath(uri)
    fs, fs_path = FileSystem.from_uri(target)
    return fs.get_file_info(fs_path).type != FileType.NotFound


def _move_uri(src_uri: str, dst_uri: str) -> None:
    """Atomically renames/moves a file across both local filesystems and cloud object stores."""
    src_target = src_uri if "://" in src_uri else os.path.abspath(src_uri)
    dst_target = dst_uri if "://" in dst_uri else os.path.abspath(dst_uri)
    fs, src_path = FileSystem.from_uri(src_target)
    _, dst_path = FileSystem.from_uri(dst_target)
    fs.move(src_path, dst_path)

    

@ray.remote
class _DatasetPrepCoordinator:
    """Cluster-wide singleton actor that serializes dataset prep across all nodes."""

    def ensure_prepared(
        self,
        dataset_name: str,
        pretrained_model_name_or_path: str,
        output_dir: str,
        max_length: int,
        max_samples: int | None = None,
    ) -> DataPrepOutput:
        os.makedirs(output_dir, exist_ok=True)
        train_path = _join_uri(output_dir, "train.parquet")
        test_path = _join_uri(output_dir, "test.parquet")

        if _uri_exists(train_path) and _uri_exists(test_path):
            print(
                f"ALREADY EXIST - HuggingFaceDataWorkflow: train_path: {train_path} and test_path: {test_path}"
            )
            return {"train_data_path": train_path, "test_data_path": test_path}

        raw_ds = load_dataset(dataset_name)
        if max_samples is not None:
            for split in raw_ds:
                limit = min(max_samples, len(raw_ds[split]))
                raw_ds[split] = raw_ds[split].select(range(limit))

        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path, use_fast=False
        )

        def tokenize_batch(batch):
            tokens = tokenizer(
                batch["text"],
                max_length=max_length,
                truncation=True,
                padding="max_length",
            )
            if "label" in batch:
                tokens["labels"] = batch["label"]
            elif "labels" in batch:
                tokens["labels"] = batch["labels"]
            return tokens

        tmp_id = uuid.uuid4().hex[:8]
        tmp_train = f"{train_path}.{tmp_id}.tmp"
        tmp_test = f"{test_path}.{tmp_id}.tmp"

        train_cols_to_remove = raw_ds["train"].column_names
        test_cols_to_remove = raw_ds["test"].column_names

        raw_ds["train"].map(
            tokenize_batch, batched=True, remove_columns=train_cols_to_remove
        ).to_parquet(tmp_train)

        raw_ds["test"].map(
            tokenize_batch, batched=True, remove_columns=test_cols_to_remove
        ).to_parquet(tmp_test)

        _move_uri(tmp_train, train_path)
        _move_uri(tmp_test, test_path)

        return {"train_data_path": train_path, "test_data_path": test_path}


@registry.register(name="prepare_huggingface_data", registry_name="workflows")
class HuggingFaceDataWorkflow:
    def __call__(
        self,
        dataset_name,
        pretrained_model_name_or_path,
        output_dir,
        max_length: int | None = 128,
        max_samples: int | None = None,
    ) -> DataPrepOutput:
        normalized_output_dir = _normalize_uri(output_dir)
        cache_key = f"{os.path.abspath(normalized_output_dir)}_{max_samples}"
        dir_hash = hashlib.md5(cache_key.encode("utf-8")).hexdigest()[:12]
        actor_name = f"prep_coordinator_{dir_hash}"
        coordinator = _DatasetPrepCoordinator.options(
            name=actor_name,
            namespace="distrops",
            lifetime="detached",
            get_if_exists=True,
        ).remote()
        return ray.get(
            coordinator.ensure_prepared.remote(
                dataset_name=dataset_name,
                pretrained_model_name_or_path=pretrained_model_name_or_path,
                output_dir=normalized_output_dir,
                max_length=max_length,
                max_samples=max_samples,
            )
        )
