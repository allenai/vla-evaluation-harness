---
benchmark: libero_pro
display_name: LIBERO-Pro
allow_reviewed_overall: true
paper_url: https://arxiv.org/abs/2510.03827
paperswithcode: https://paperswithcode.co/benchmark/libero-pro
metric:
  name: success_rate
  unit: '%'
  range:
  - 0
  - 100
  higher_is_better: true
suites:
- mean_pos_task
- mean_task
- mean_pos
- mean_sem
- mean_obj
- mean_env
- mean_ori
- goal_task
- spatial_task
- long_task
- object_task
- goal_pos
- spatial_pos
- long_pos
- object_pos
- goal_sem
- spatial_sem
- long_sem
- object_sem
- goal_obj
- spatial_obj
- long_obj
- object_obj
- goal_env
- spatial_env
- long_env
- object_env
- goal_ori
- spatial_ori
- long_ori
- object_ori
aggregation:
  keys:
  - mean_task
  - mean_pos
  - mean_sem
  - mean_obj
  means:
    mean_task:
    - goal_task
    - spatial_task
    - long_task
    - object_task
    mean_pos:
    - goal_pos
    - spatial_pos
    - long_pos
    - object_pos
    mean_sem:
    - goal_sem
    - spatial_sem
    - long_sem
    - object_sem
    mean_obj:
    - goal_obj
    - spatial_obj
    - long_obj
    - object_obj
    mean_env:
    - goal_env
    - spatial_env
    - long_env
    - object_env
    mean_ori:
    - goal_ori
    - spatial_ori
    - long_ori
    - object_ori
    mean_pos_task:
    - mean_pos
    - mean_task
---

**Standard**: LIBERO-Pro ([2510.03827](https://arxiv.org/abs/2510.03827)) evaluates a policy trained on LIBERO on its four suites (`goal`, `spatial`, `long`, `object`), 10 tasks each, 50 episodes per task, under each perturbation: `task` (a different task in the same scene), `pos` (object positions swapped), `sem` (the instruction reworded), `obj` (objects restyled) and `env` (another scene); `ori` is the unperturbed task. The overall is the mean of `task`, `pos`, `sem` and `obj`, each averaged over the four suites. The number of evaluation episodes or seeds and how the policy was trained (fewer or no demonstrations, other data, zero-shot, scripted primitives) are not deviations. A deviation is tuning, developing or training on the perturbed tasks or their evaluation seeds or scenes, privileged simulator state, edited instructions, or a metric other than the success rate.

## Scoring
- `{suite}_{perturbation}`: one suite under one perturbation, as printed.
- `mean_{perturbation}`: that perturbation averaged over all four suites. The board computes it from the four suite cells when they are reported; a paper's own four-suite average is used otherwise. An average over fewer suites is not a `mean_` key.
- `overall`: mean of `mean_task`, `mean_pos`, `mean_sem` and `mean_obj` (as in PEAR, 2611.18562). A reviewer may supply a reported overall after verifying the same four perturbations and equal weighting. Exclude `ori` and `env`.
- `mean_pos_task`: mean of `mean_pos` and `mean_task`, for the many papers that report only those two.
