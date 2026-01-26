# Neural Architecture Search (NAS) with Mase and Optuna

1. Define search space
2. Write the model constructor
3. Write the objective function
4. Go!


Optuna provides a few samples
1. `GridSampler`
2. `RandomSampler`
3. `TPESampler`

We set up the NAS using 

```py
study = optuna.create_study(
    direction="maximize",
    study_name="bert-tiny-nas-study",
    sampler=sampler,
)
study.optimize(
    objective,
    n_trials=1,
    timeout=60 * 60 * 24,
)
```

