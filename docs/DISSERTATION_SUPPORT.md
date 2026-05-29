# Dissertation Support Notes (Ethics + Research Framing)

## Spatio-temporal analysis

The unified dataset produced by the pipeline is explicitly spatio-temporal:

- Spatial: each observation is a point geometry in `EPSG:4326` plus engineered spatial context features (OSM road-length proxies and nearest land-use category/distance).
- Temporal: timestamps are standardized to `timestamp_utc` and used to generate time-of-day and weekly-cycle features.

Recommended dissertation angles:

- Compare temporal generalization (time-based splits) vs random splits.
- Analyse stability of spatial patterns across time windows (weekday vs weekend; rush-hour vs off-peak).
- Test different spatial aggregation resolutions (e.g., 100m vs 250m vs 500m grid cells).

## Open data ethics and limitations

Key points to cover:

- **Data representativeness**: noise sensors or observations may be sparse and biased toward specific road corridors or boroughs, causing spatial sampling bias.
- **Proxy variables**: OpenStreetMap road density is a proxy for traffic exposure and may not capture time-varying volume or speed; discuss uncertainty and how it affects interpretation.
- **Privacy**: avoid publishing raw point locations if they are derived from sensitive sources; aggregate to grids before sharing maps or results.
- **Transparency and reproducibility**: document dataset sources, date of download, and preprocessing steps; keep raw and processed datasets separate.
- **Fairness**: interpret model performance across areas; errors may correlate with socio-economic differences due to sensor placement and urban form.

## Suggested evaluation protocol

- Use a **time-based holdout** to avoid leakage when temporal autocorrelation exists.
- Report MAE, RMSE, and R².
- Add spatial error summaries (optional): map residual means by grid cell to identify systematic under/overestimation.

## Suggested extensions (optional)

- Replace forecast weather with historical weather observations for retrospective studies.
- Add a neural sequence model (LSTM) if dense time-series per location exists; otherwise tree models are typically more data-efficient.
