"""Filesystem-agnostic URI utilities supporting local paths and cloud object stores (S3/GCS)."""

import io
import os
import posixpath
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import torch
from pyarrow.fs import FileSelector, FileSystem, FileType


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
        if norm_path in (".", "/"):
            norm_path = ""
        return urlunsplit(
            (parsed.scheme, parsed.netloc, norm_path, parsed.query, parsed.fragment)
        )
    return os.path.abspath(path)


def join_uri(base: str, *parts: str) -> str:
    """Joins path segments for both cloud URIs and local paths."""
    normalized_base = normalize_uri(base)
    if is_remote_uri(normalized_base):
        cleaned_parts = [p.strip("/") for p in parts if p]
        return (
            "/".join([normalized_base, *cleaned_parts])
            if cleaned_parts
            else normalized_base
        )
    return os.path.join(normalized_base, *parts)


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
    parent_dir = (
        posixpath.dirname(fs_path)
        if is_remote_uri(normalized)
        else os.path.dirname(fs_path)
    )
    if parent_dir:
        fs.create_dir(parent_dir, recursive=True)

    buffer = io.BytesIO()
    torch.save(state_dict, buffer)
    with fs.open_output_stream(fs_path) as f:
        f.write(buffer.getvalue())
    return normalized


def delete_uri_dir(dir_uri: str, prune_empty_parent: bool = True) -> None:
    """
    Deletes a directory (local or cloud URI) via PyArrow FileSystem and
    removes its immediate parent directory if it becomes completely empty.
    """
    normalized = normalize_uri(dir_uri)
    fs, fs_path = FileSystem.from_uri(normalized)
    try:
        fs.delete_dir(fs_path)
    except OSError:
        return

    if prune_empty_parent:
        parent_dir = (
            posixpath.dirname(fs_path)
            if is_remote_uri(normalized)
            else os.path.dirname(fs_path)
        )
        if not parent_dir or parent_dir in ("/", "."):
            return
        try:
            info = fs.get_file_info(parent_dir)
            if (
                info.type == FileType.Directory
                and len(fs.get_file_info(FileSelector(parent_dir))) == 0
            ):
                fs.delete_dir(parent_dir)
        except OSError:
            pass


def sync_dir_to_remote(local_dir: str, remote_dir_uri: str) -> None:
    """Uploads all TensorBoard event files from `local_dir` to `remote_dir_uri` via PyArrow FS."""
    fs, remote_base = FileSystem.from_uri(remote_dir_uri)
    fs.create_dir(remote_base, recursive=True)
    for fname in os.listdir(local_dir):
        local_file = os.path.join(local_dir, fname)
        if os.path.isfile(local_file):
            remote_file = f"{remote_base.rstrip('/')}/{fname}"
            with (
                open(local_file, "rb") as src,
                fs.open_output_stream(remote_file) as dst,
            ):
                dst.write(src.read())


def cleanup_stale_tmp_files(dir_uri: str) -> None:
    """Removes orphaned *.tmp files left behind"""
    normalized = normalize_uri(dir_uri)
    fs, fs_path = FileSystem.from_uri(normalized)
    try:
        info = fs.get_file_info(fs_path)
        if info.type != FileType.Directory:
            return
        for entry in fs.get_file_info(FileSelector(fs_path)):
            if entry.type == FileType.File and entry.base_name.endswith(".tmp"):
                fs.delete_file(entry.path)
    except OSError:
        pass
