---
benchmark: vlabench
display_name: VLABench
paper_url: https://arxiv.org/abs/2412.18194
paperswithcode: https://paperswithcode.co/benchmark/vlabench
metric:
  name: success_rate
  unit: '%'
  range:
  - 0
  - 100
  higher_is_better: true
suites:
- avg_PS
- avg_SR
- avg_IS
- in_dist_PS
- cross_category_PS
- commonsense_PS
- semantic_instruction_PS
- unseen_texture_PS
- in_dist_SR
- cross_category_SR
- commonsense_SR
- semantic_instruction_SR
- unseen_texture_SR
- in_dist_IS
- cross_category_IS
- commonsense_IS
- semantic_instruction_IS
- unseen_texture_IS
aggregation:
  keys:
  - avg_PS
  means:
    avg_PS:
    - in_dist_PS
    - cross_category_PS
    - commonsense_PS
    - semantic_instruction_PS
    - unseen_texture_PS
    avg_SR:
    - in_dist_SR
    - cross_category_SR
    - commonsense_SR
    - semantic_instruction_SR
    - unseen_texture_SR
    avg_IS:
    - in_dist_IS
    - cross_category_IS
    - commonsense_IS
    - semantic_instruction_IS
    - unseen_texture_IS
---

**Standard**: VLABench ([2412.18194](https://arxiv.org/abs/2412.18194), [evaluation tracks](https://github.com/OpenMOSS/VLABench)) evaluates a policy on five tracks: `in_dist` (track 1, in-distribution), `cross_category` (track 2), `commonsense` (track 3), `semantic_instruction` (track 4) and `unseen_texture` (track 6). Each track reports the progress score (PS), the success rate (SR) and the intention score (IS). The overall is the progress score averaged over the five tracks. Track 5 (cross-task) has no fixed task set and is not tracked. The first VLABench paper's pre-track tables (seen/unseen base and commonsense, language generalization, unseen and composite tasks) use another protocol.

## Scoring
- `{track}_{PS|SR|IS}`: one track and metric, as printed.
- `avg_{PS|SR|IS}`: that metric averaged over the five tracks. The board computes it from the five track cells when they are reported; a paper's own five-track average is used otherwise. An average over other tracks is not an `avg_` key.
- `overall`: `avg_PS`.
