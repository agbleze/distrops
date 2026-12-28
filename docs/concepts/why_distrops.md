# Why `distrops`?

**Plug your bespoke research modules into the Python ML ecosystem and execute the resulting workflows at distributed scale.**

`distrops` is a declarative composition and distributed execution layer built on Ray. It is designed for ML teams that want the velocity of declarative configuration without sacrificing control over custom modeling, multi-stage data pipelines, or distributed resource efficiency.

---

```mermaid
flowchart TB
    subgraph Top["1. Open-World Python & Research Layer (Zero Lock-In)"]
        direction TB
        ECO["Python ML Ecosystem\nPyTorch | Hugging Face | Optuna | Scikit-Learn"]:::worker
        BESPOKE["Bespoke Research Modules\nCustom .py Plugins | Registered Classes | Wheels"]:::actor
    end

    subgraph Core["2. distrops Declarative & Compile-Time Layer"]
        direction TB
        YAML["Declarative YAML Manifest\n_target_ | _partial_ | _registry_ | _search_space_"]:::storage
        GUARD["Pre-Flight Static Compiler\nSignature Audit & TypedDict DAG Validation"]:::control
        YAML --> GUARD
    end

    subgraph Bottom["3. Ray Distributed Execution & Hygiene Layer"]
        direction TB
        EXEC["Isolated Stage Execution & Fractional GPUs\nIdempotent Data Sync | Global Checkpoint Pruning"]:::worker
    end

    ECO & BESPOKE --> YAML
    GUARD --> EXEC
```


## The Industry Gap: The "Prototype-to-Cluster" Tax

When moving machine learning workflows from a single-GPU prototype to distributed multi-trial execution, engineering teams typically choose between two flawed extremes:

1. **Schema-Locked Frameworks (e.g., Ludwig, Trainer Wrappers):** Declarative AutoML and trainer frameworks accelerate standard supervised templates, but impose rigid schema and subclass boundaries. The moment researchers introduce a custom loss function, novel architecture, or multi-stage data pipeline, teams are forced to fight framework hooks or fork internal trainers.
2. **DIY Distributed Plumbing (`ray`, `torch.distributed`):** Building directly on low-level distributed primitives preserves modeling freedom, but imposes a heavy **orchestration rewrite tax**—forcing every team to repeatedly engineer boilerplate for stage sequencing, GPU memory isolation, inter-stage data handoffs, hyperparameter search wiring, and checkpoint pruning.

**`distrops` eliminates both bottlenecks.** It brings declarative YAML composition and Ray-native distributed execution to **arbitrary Python, PyTorch, Hugging Face and the larger framework ecosystem **—separating domain logic from cluster orchestration without locking you into an opinionated schema.

---

## Architectural Comparison

| Capability | Declarative AutoML (e.g., Ludwig) | Raw Ray / PyTorch Scripts | `distrops` |
| :--- | :--- | :--- | :--- |
| **Model & Loop Freedom** | Constrained to framework's internal ECD / trainer schema | Unlimited (manual plumbing) | **Unlimited** — compose native `transformers`, `torch`, or bespoke Python classes directly |
| **Zero-Coupling Custom Modules** | Must implement framework encoder/decoder interfaces | Yes (manual serialization) | **Yes** — standalone `.py` files & wheels run on workers with zero framework imports |
| **Multi-Stage DAG Composition** | Fixed preprocessing → model pipeline | Manual task chaining | **Custom DAG Composition** — sequential stages defined by user with compile-time `TypedDict` interface contracts |
| **Cross-Stage Hyperparameter Search** | Limited to schema-exposed hyperparameters | Custom `param_space` wiring | **Universal** — mark any argument at any stage or `_partial_` factory depth with `_search_space_` |
| **Cluster & Storage Hygiene** | Built-in Ray execution | Custom actors & callbacks required | **Built-in** — fractional GPU packing, idempotent data caching, and global checkpoint pruning |

---

## Three Core Architectural Commitments
## The `L · E · S` Philosophy

Three core principles that bridge raw distributed primitives and rigid no-code engines—**Just Declare**:

<div class="grid cards" markdown>

-   :material-layers-triple:{ .lg .middle } **L — Leverage**

    ---

    **Build on the existing ecosystem.**  
    Reuse existing classes, functions, models, optimizers, and schedulers from PyTorch, Hugging Face, and Optuna directly through YAML configuration and namespace-isolated registry resolution.

    ---

    [:octicons-arrow-right-24: Explore Registry & Resolution](../concepts/registry.md)

-   :material-flask-outline:{ .lg .middle } **E — Experiment**

    ---

    **Bring your own ideas.**  
    Introduce custom Python modules, adapt interfaces, and combine bespoke research components with off-the-shelf ecosystem implementations—zero framework lock-in or codebase edits required.

    ---

    [:octicons-arrow-right-24: Building & Distributing Plugins](../how_to/how_to_register_plugin.md)

-   :material-lan:{ .lg .middle } **S — Scale**

    ---

    **Execute composed workflows at distributed scale.**  
    Leverage Ray Placement Groups, fractional GPU packing, idempotent data caching, and global checkpoint pruning without writing distributed orchestration boilerplate.

    ---

    [:octicons-arrow-right-24: Distributed Execution Internals](../how_to/compose_workflow_from_tasks.md)

</div>



### 1. Open-World Ecosystem Composition
You never choose between established libraries and custom research code. `distrops` treats off-the-shelf ecosystem packages (`transformers`, `torch`, `optuna`) and bespoke user modules identically—resolving, hydrating, and distributing them across worker nodes without forcing framework lock-in.

### 2. Fail-Fast Compile-Time Guarantees
Distributed compute is too expensive to fail hours into a run due to a typo in a stage output key or an un-sampled hyperparameter distribution. `distrops` validates import paths, factory signatures, and cross-stage `TypedDict` contracts statically on the driver before allocating a single GPU.

### 3. Production Hygiene as a Default
Operational concerns such as preventing concurrent trials from duplicating dataset preprocessing, isolating CUDA memory across sequential stages, packing multiple trials onto fractional GPUs, and pruning suboptimal model weights, are handled automatically by the runtime rather than left as an exercise for the researcher.

---

## Next Steps

* [**Getting Started**](../tutorials/getting_started.md) — Install `distrops` and run your first single-run baseline and distributed HPO sweep in 60 seconds.
* [**Building & Distributing Plugins**](../how_to/how_to_register_plugin.md) — See how standalone research scripts, registered components, and Python wheels plug into `distrops`.
