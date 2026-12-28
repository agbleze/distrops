# Contributing, Testing & Release Pipeline

Thank you for contributing to `distrops`. This guide covers local development setup, code quality standards, testing conventions for distributed Ray and cloud URI components, and the automated release workflow.

---

## 1. Local Development Setup

`distrops` uses **Poetry** (`>=1.7`) for dependency resolution, virtual environment management, and wheel packaging across Python `>=3.10`.

1. **Clone and install all runtime, dev, and docs dependencies:**

```bash
git clone https://github.com/agbleze/distrops.git
cd distrops
poetry install --with dev,docs
```

2. **Verify the CLI and local Ray runtime:**

```bash
poetry run distrops --help

poetry run pytest -v
```

---

## 2. Code Formatting & Linting Standards (`Ruff`)

All pull requests and commits to `main` must pass **Ruff** formatting and lint checks with zero warnings:

```bash
# Auto-format code (88-char line length, Black-compatible)
poetry run ruff format .

# Run static lint checks (pycodestyle, pyflakes, isort, bugbear, bandit, simplify)
poetry run ruff check .
```

### Key Engineering Conventions

* **Filesystem Agnosticism:** Prefer location-agnostic file operations over local-only calls (such as raw os.makedirs, os.path.exists, os.replace, or shutil.rmtree) on user-configured data or checkpoint paths. Therefore, route storage operations through `distrops.utils.uri_utils` (`normalize_uri`, `join_uri`, `uri_exists`, `move_uri`, `save_torch_state_dict`, `delete_uri_dir`) so both local disks and Cloud object stores (`s3://`/`gs://`) work identically.

* **Narrow Exception Handling:** Avoid bare `except Exception: pass` (`BLE001` / `S110`). Catch explicit exceptions (such as `OSError`) and log actionable warnings via `logging.getLogger(__name__)`.

* **Explicit Public Exports:** Maintain `__all__` in package `__init__.py` modules so static analyzers and `mkdocstrings` expose a clean public API surface.

---

## 3. Testing Conventions (`pytest`)

Test suites live under `tests/` (`tests/test_distrops.py` and `tests/test_uri_utils.py`).

### Unit & Integration Testing Patterns

* **Isolated Temporary Filesystems (`tmp_path`):** Write synthetic fixtures (`pd.DataFrame(...).to_parquet(tmp_path / "train.parquet")`) inside `pytest`'s `tmp_path` fixture so tests remain hermetic and leave zero artifacts on disk.

* **Ray Cluster Lifecycle Hygiene:** Any test spinning up a local Ray cluster (`ray.init(...)`) must wrap execution in `try ... finally: ray.shutdown()` to prevent actor name collisions or port leaks across tests.

* **Mocking Cloud Object Stores (`s3://`, `gs://`):** Because `pyarrow.fs.FileSystem` is a Cython extension type, patch the module-level class reference (`unittest.mock.patch("distrops.utils.uri_utils.FileSystem")`) rather than patching `.from_uri` directly on the Cython class.

* **Python 3.10 `TypedDict` Compatibility:** When writing unit tests for optional `TypedDict` outputs, define a base `TypedDict` and subclass it with `total=False` (`class ChildOut(BaseOut, total=False): ...`) rather than importing `typing.NotRequired` (which was introduced in Python 3.11).

Run the full suite:
```bash
poetry run pytest -v
```
---

## 4. Documentation Builds (`MkDocs Material`)

Documentation source files reside in `docs/` and are configured in `mkdocs.yml` with `mkdocstrings` auto-generated API references.

* **Preview locally with live reload:** 

```bash
poetry run mkdocs serve
```

* **Run strict build verification (fails on broken links, missing nav entries, or docstring warnings):**

```bash
poetry run mkdocs build --strict
```


---

## 5. Automated CI/CD & Semantic Versioning

```mermaid
flowchart TB
    subgraph Local["1. Contributor Pre-Push Verification"]
        direction TB
        LINT["poetry run ruff format --check . && ruff check ."]:::control
        TEST["poetry run pytest -v\n(tmp_path + Ray lifecycle hygiene)"]:::worker
        DOCS["poetry run mkdocs build --strict"]:::storage
        LINT --> TEST --> DOCS
    end

    subgraph CI["2. GitHub Actions Automation (Push to main)"]
        direction TB
        SEM{"Conventional Commit\nPrefix?"}:::control
        REL["feat: / fix: / BREAKING CHANGE:\npython-semantic-release -> Tag, Changelog & PyPI Wheel"]:::actor
        SITE["docs: / chore: / test:\nDeploy MkDocs Material -> GitHub Pages"]:::worker
        SEM -->|"Release Commit"| REL
        SEM -->|"Non-Release Commit"| SITE
    end

    DOCS -->|"git push origin main"| SEM
```


`distrops` uses **Conventional Commits** and **`python-semantic-release`** in GitHub Actions to automate versioning, `CHANGELOG.md` generation, PyPI wheel publishing, and GitHub Pages documentation deployment on every push to `main`:

| Commit Prefix | SemVer Bump | Example Commit Message |
| :--- | :--- | :--- |
| **`fix:`** | Patch (`0.1.0` → `0.1.1`) | `fix: resolve relative storage_path via PyArrow URI normalization` |
| **`feat:`** | Minor (`0.1.1` → `0.2.0`) | `feat: add tabular classification task and feature scaler plugin` |
| **`feat!:`** / `BREAKING CHANGE:` | Major (`0.2.0` → `1.0.0`) | `feat!: require TypedDict return annotations on all workflow tasks` |
| **`docs:`**, **`chore:`**, **`test:`**, **`refactor:`** | No PyPI release (updates docs/repo only) | `docs: add developer architecture and contributing guides` |

### Pre-Push Release Checklist
Before pushing a `fix:` or `feat:` commit to `main`:

1. Verify all runtime imports in `src/distrops/` are declared under `[tool.poetry.dependencies]` in `pyproject.toml`.

2. Run:
 ```bash
 poetry run ruff format --check 
 poetry run ruff check 
 poetry run pytest -v 
 poetry run mkdocs build --strict
 ```

3. (Optional) Build the wheel (`poetry build`) and verify `distrops --help` in a clean virtual environment.
