# Distrops — Plug your bespoke modules into your favorite ecosystem on scale.

A turnkey to leverage the existing Python ecosystem, bring in bespoke research ideas, compose them together, and execute the resulting workflows at distributed scale.


## The idea behind distrops

Researchers and engineers already have access to an enormous ecosystem of Python classes, functions, methods, and libraries.

They shouldn't have to rewrite those components, build custom orchestration around every experiment, or commit to a single framework's way of doing things.

With distrops, you can:

- Reference existing Python objects through configuration.
- Resolve and compose those objects into executable workflows.
- Bring your own custom modules and research ideas.
- Combine bespoke components with existing ecosystem components.
- Experiment with different combinations without rebuilding the orchestration layer.
- Execute composed workflows through distributed infrastructure.

The framework provides the orchestration, while users retain freedom over the components they want to use.


## A concrete example: bespoke loss + PyTorch Adam

Suppose you want to experiment with a custom loss function but use the established Adam optimizer from PyTorch.

![bring_your_module](../assets/custom_loss_and_existing_optim_workflow.png)


From this example, the user does not choose between their own implementation and the existing ecosystem but use both declaratively.

The same principle exhibited in this example applies to every other such as data selection, feature engineering, model architectures, evaluation functions, statistical methods, optimization algorithms, and other compatible Python components.


## The value proposition

- Leverage
Reuse the Python ecosystem.

- Experiment
Bring your own ideas.

- Scale
Execute composed workflows distributedly.



# Distrops

### Plug your bespoke modules into your favorite ecosystem on scale.

A declarative, extensible framework for composing existing Python components and custom research ideas into executable, distributed workflows.

Leverage the ecosystem. Bring your own ideas. Experiment without rebuilding the orchestration.


