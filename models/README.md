# Trained models shipped with the application

`surrogate/` holds the XGBoost surrogate trained by the full task-9 run
(`python -m potato_opt.surrogate.dataset --full` then `python -m potato_opt.surrogate.model --full`
on GitHub Actions, workflow "Heavy experiments", experiment `surrogate`).
`surrogate.json` lists the features and settings the models expect.

The API uses the surrogate only near the site it was trained on (`configs/api.yaml`,
`surrogate.max_distance_km`); elsewhere it runs AquaCrop directly.

Current models: GitHub Actions run 49266281731 (2026-12-14), 20000 Latin-hypercube samples,
first-stage irrigation threshold 20-90 %. Held-out R2: yield 0.959, irrigation 0.969,
season length 0.99998 (`docs/results/task09_surrogate/metrics.json`). No crop failure
occurred in the training data, so no failure classifier was fitted (`failure.json` absent).
