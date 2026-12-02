# How to register your python objects to be use in workflows

## Introduction
distrops establishes a registry boundary that interface with declaraed objects in yaml config file. To ensure that self-defined and custom tasks and objects declared in config file are accessible by workflow executuion, they need to be registered in the distrops registry.


## Decorator pattern: register your python classes and functions

```pyodide
import distrops

print("Installing distrops...")
await micropip.install("distrops")
print("done!")
```

