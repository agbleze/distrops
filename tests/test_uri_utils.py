from unittest.mock import MagicMock, patch

import torch
from pyarrow.fs import FileType

from distrops.utils.uri_utils import (
    cleanup_stale_tmp_files,
    is_remote_uri,
    join_uri,
    move_uri,
    normalize_uri,
    save_torch_state_dict,
    uri_exists,
)


def test_normalize_and_join_uri_local_and_s3(tmp_path):
    assert is_remote_uri("s3://my-bucket/data") is True
    assert (
        normalize_uri("s3://my-bucket/data//raw/../processed/")
        == "s3://my-bucket/data/processed"
    )
    assert normalize_uri("s3://my-bucket/") == "s3://my-bucket"
    assert (
        join_uri("s3://my-bucket/data/", "train.parquet")
        == "s3://my-bucket/data/train.parquet"
    )

    rel_dir = tmp_path / "sub" / ".." / "final"
    assert is_remote_uri(str(rel_dir)) is False
    assert normalize_uri(str(rel_dir)) == str(tmp_path / "final")
    assert join_uri(str(rel_dir), "model.pt") == str(tmp_path / "final" / "model.pt")


def test_local_uri_exists_move_and_save_state_dict(tmp_path):
    ckpt_uri = str(tmp_path / "nested" / "weights.pt.tmp")
    final_uri = str(tmp_path / "nested" / "weights.pt")

    assert uri_exists(ckpt_uri) is False

    weights = {"weight": torch.tensor([1.0, 2.0])}
    saved = save_torch_state_dict(weights, ckpt_uri)
    assert saved == ckpt_uri
    assert uri_exists(ckpt_uri) is True

    move_uri(ckpt_uri, final_uri)
    assert uri_exists(ckpt_uri) is False
    assert uri_exists(final_uri) is True

    loaded = torch.load(final_uri, weights_only=True)
    assert torch.equal(loaded["weight"], weights["weight"])


def test_s3_uri_operations_delegate_to_pyarrow_fs():
    mock_fs = MagicMock()
    mock_fs.get_file_info.return_value.type = FileType.File
    mock_stream = MagicMock()
    mock_fs.open_output_stream.return_value.__enter__.return_value = mock_stream

    with patch("distrops.utils.uri_utils.FileSystem") as mock_fs_cls:
        mock_fs_cls.from_uri.side_effect = [
            (mock_fs, "my-bucket/data/train.parquet"),
            (mock_fs, "my-bucket/data/train.parquet.tmp"),
            (mock_fs, "my-bucket/data/train.parquet"),
            (mock_fs, "my-bucket/ckpts/best_model.pt"),
        ]

        assert uri_exists("s3://my-bucket/data/train.parquet") is True

        move_uri(
            "s3://my-bucket/data/train.parquet.tmp", "s3://my-bucket/data/train.parquet"
        )
        mock_fs.move.assert_called_once_with(
            "my-bucket/data/train.parquet.tmp", "my-bucket/data/train.parquet"
        )

        saved = save_torch_state_dict(
            {"bias": torch.tensor([0.5])}, "s3://my-bucket/ckpts/best_model.pt"
        )
        assert saved == "s3://my-bucket/ckpts/best_model.pt"
        mock_fs.create_dir.assert_called_once_with("my-bucket/ckpts", recursive=True)
        assert mock_stream.write.called


def test_cleanup_stale_tmp_files_removes_only_tmp(tmp_path):
    valid_parquet = tmp_path / "train.parquet"
    stale_tmp_1 = tmp_path / "train.parquet.a1b2c3d4.tmp"
    stale_tmp_2 = tmp_path / "test.parquet.e5f6g7h8.tmp"

    valid_parquet.write_bytes(b"parquet-data")
    stale_tmp_1.write_bytes(b"partial-1")
    stale_tmp_2.write_bytes(b"partial-2")

    cleanup_stale_tmp_files(str(tmp_path))

    assert valid_parquet.exists() is True
    assert stale_tmp_1.exists() is False
    assert stale_tmp_2.exists() is False
