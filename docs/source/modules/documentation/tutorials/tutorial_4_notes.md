# Unstructured Pruning

Pruning aims to reduce size and complexity. This is done through removing unnecessary parameters (weights and connections) or even structural components (neurons, filters, or layers).

## Pruning Pass

Has it's own config

```py
pruning_config = {
    "weight": {
        "sparsity": 0.5,
        "method": "l1-norm",
        "scope": "local",
    },
    "activation": {
        "sparsity": 0.5,
        "method": "l1-norm",
        "scope": "local",
    },
}
mg, _ = passes.prune_transform_pass(mg, pass_args=pruning_config)
```

- Sparsity: $[0,1]$, proportion of elements in the model that should be pruned (set to zero)
- method: the pruning method, e.g. `Random` `L1-Norm`
- scope: `local` or `global`. not sure what is meant

`INFO` logs show when something has been pruned (set to zero).


