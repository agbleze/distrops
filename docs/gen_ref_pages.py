"""Generate virtual API reference pages and navigation automatically from src/distrops/."""

from pathlib import Path

import mkdocs_gen_files

nav = mkdocs_gen_files.Nav()
root = Path(__file__).parent.parent
pkg_root = root / "src" / "distrops"

for path in sorted(pkg_root.rglob("*.py")):
    rel_path = path.relative_to(pkg_root)
    parts = rel_path.with_suffix("").parts

    # Skip all __init__.py files and private modules (_*.py)
    if parts[-1] == "__init__" or parts[-1].startswith("_"):
        continue

    doc_path = rel_path.with_suffix(".md")
    full_doc_path = Path("reference", doc_path)

    nav[parts] = doc_path.as_posix()

    with mkdocs_gen_files.open(full_doc_path, "w") as fd:
        ident = ".".join(("distrops",) + parts)
        fd.write(f"# `{ident}`\n\n::: {ident}\n")

    mkdocs_gen_files.set_edit_path(full_doc_path, path.relative_to(root))

with mkdocs_gen_files.open("reference/SUMMARY.md", "w") as nav_file:
    nav_file.writelines(nav.build_literate_nav())
