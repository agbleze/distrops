"""Filesystem-agnostic URI utilities supporting local paths and cloud object stores (S3/GCS)."""

import io
import os
import posixpath
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import torch
from pyarrow.fs import FileSystem, FileType


def is_remote_uri(path: str) -> bool:
    """Determines if a given URI is a remote cloud object store (S3/GCS) or a local path."""
    return "://" in path

def normalize_uri(path: str) -> str:
    """Normalizes both local paths and cloud URIs (s3://, gs://) 
    without corrupting '://' scheme.
    Resolves relative local paths via `os.path.abspath` and cleans redundant slashes
    or `..` segments inside remote URIs.
    """
    if is_remote_uri(path):
        parsed = urlsplit(path)
        norm_path = posixpath.normpath(parsed.path) if parsed.path else ""
        if norm_path == ".":
            norm_path = ""
        return urlunsplit((parsed.scheme, parsed.netloc, norm_path, parsed.query, parsed.fragment))
    return os.path.abspath(path)


def join_uri(base: str, filename: str) -> str:
    """Joins a base path or URI with a filename, preserving both cloud URI and local paths."""
    normalized_base = normalize_uri(base)
    if is_remote_uri(normalized_base):
        return f"{normalized_base}/{filename}"
    return os.path.join(normalized_base, filename)


def uri_exists(uri: str) -> bool:
    """Checks file existence across both local filesystems and cloud object stores (S3/GCS)."""
    target = normalize_uri(uri)
    fs, fs_path = FileSystem.from_uri(target)
    return fs.get_file_info(fs_path).type != FileType.NotFound


def move_uri(src_uri: str, dst_uri: str) -> None:
    """Atomically renames/moves a file across both local filesystems and cloud object stores."""
    src_target = normalize_uri(src_uri)
    dst_target = normalize_uri(dst_uri)
    fs, src_path = FileSystem.from_uri(src_target)
    _, dst_path = FileSystem.from_uri(dst_target)
    fs.move(src_path, dst_path)


def save_torch_state_dict(state_dict: dict[str, Any], target_uri: str) -> str:
    normalized = normalize_uri(target_uri)
    fs, fs_path = FileSystem.from_uri(normalized)
    parent_dir  = posixpath.dirname(fs_path) if is_remote_uri(normalized) else os.path.dirname(fs_path)
    if parent_dir:
        fs.create_dir(parent_dir, recursive=True)
        
    buffer = io.BytesIO()
    torch.save(state_dict, buffer)
    with fs.open_output_stream(fs_path) as f:
        f.write(buffer.getvalue())
    return normalized