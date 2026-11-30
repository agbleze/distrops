# Registry: the boundary between configuration and Execution

## Introduction

The registry is the interface between declarative configuration and executable Python objects.

The YAML configuration expresses what should be composed. The registry resolves names into Python objects that the framework can instantiate, configure, and execute.

## Registry Structure

distrops uses a so-called hierarchical namespace registry, where a single registry store is defined and used to 
organize various objects. The objects are organize into registry_name that namespaces the them. The default registry name 
used when one is not provided for registering objects is 'default'

Objects must be search from the registry they were registered in by definining the registry_name.


![registry](../assets/registry.png)


This diagram communicates a fundamental design principle: configuration does not need to contain executable Python code; it refers to registered objects through a controlled interface.