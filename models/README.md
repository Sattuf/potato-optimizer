# Trained models shipped with the application

`surrogate/` holds the XGBoost surrogate trained by the full task-9 run
(`python -m potato_opt.surrogate.dataset --full` then `python -m potato_opt.surrogate.model --full`
on GitHub Actions, workflow "Heavy experiments", experiment `surrogate`).
`surrogate.json` lists the features and settings the models expect.

The API uses the surrogate only near the site it was trained on (`configs/api.yaml`,
`surrogate.max_distance_km`); elsewhere it runs AquaCrop directly.
