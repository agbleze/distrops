# Preflight DAG validation

Before spinning resources to run the workflow declared, the declared workflow in the configuration file is checked and workflow is not run but rather opportuity is given to the use to fix any inappropriate declaration.



## A valid workflow graph.

## An invalid workflow graph.

## The validation errors produced.

## Why validation happens before expensive execution.

## what the validator checks in the actual implementation: 
- dependency consistency, missing components, invalid references, cycles, or other supported checks.

Don't promise checks that the current implementation doesn't perform.


