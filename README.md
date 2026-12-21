# EGRLoc: Evidence-Guided Geometric Refinement for Finding Localization in Photographed Chest Radiographs

EGRLoc predicts a finding-specific box in a photograph of a displayed chest radiograph. Its front ends share a frozen DenseNet-121.

| Stage | Role | Output |
|---|---|---|
| **GeoDistill** | Direct localization from final features | Geometric box `b_G` |
| **RespAlign** | Paired response distillation; late LayerCAM-style readout at inference | Response map `M` and decoded box `b_R` |
| **EviRefine** | Bounded correction using box agreement, response statistics and local appearance | Refined box |

This repository implements the three stages and their evaluation on prepared inputs. The [data guide](docs/data.md) describes the cohorts, supervision and access conditions.

## Install and check

```bash
python -m pip install -r requirements.txt
python examples/synthetic_check.py
PYTHONPATH=src python -m unittest discover -s tests -v
```

For fixed CPU test dependencies, see [the environment notes](docs/environment.md) and inline comments in [requirements-reproduction.txt](requirements-reproduction.txt).

## GeoDistill

Run the two stages separately for each finding, using cached raw final features
from the matching frozen DenseNet and **source-training data only**:

```bash
python src/mechloc/train_geodistill.py teacher --data digital_train.npz \
    --out checkpoints/geometry_teacher.pt
python src/mechloc/train_geodistill.py student --data registered_train.npz \
    --teacher checkpoints/geometry_teacher.pt --out checkpoints/geometry_student.pt
```

- Both NPZ files contain `f_clean` `(N,C,H,W)` and `group` `(N,)` of Unicode
  grouping IDs (namespace IDs by digital source if needed). Supply a boolean
  `dev` vector for the historical train/dev split, or omit it for a seeded
  approximately 80/20 group split. The outer evaluation set must remain separate.
- Teacher NPZ: `boxes` `(N,4)` are normalized digital expert corners
  `(x0,y0,x1,y1)` with positive area and exclusive upper bounds.
- Student NPZ: `f_photo` matches `f_clean` row for row; `H` `(N,3,3)` maps
  digital pixels to photograph pixels on the 224 grid. Include only accepted
  registrations. The student starts from the teacher weights, then fits to the
  clipped axis-aligned enclosure of the four transported teacher corners.

Both stages use full-batch Adam with grouped early stopping. The validation
loss uses upright features; training pairs original and width-flipped cached
features with the corresponding original and reflected corner targets.
Pointwise operations followed by global average pooling give the same box
for both feature orders. The two targets therefore supervise one prediction.
The entry point saves `GeoHead.state_dict()`; use `to_corners(head(features))` to
obtain predictions. It does not perform image registration, backbone fitting,
or cohort-specific cross-fitting; those partitions must be prepared separately.

## RespAlign

For attribution, use an evaluation-mode torchvision DenseNet. `spatial_attribution` folds the adapter into the logit readout and differentiates only from the late feature tap. It works with fully frozen parameters and under `torch.no_grad()`; it leaves parameter gradients untouched. `training_response` is the differentiable final-feature CAM used for distillation. `class_response` returns a diagnostic logit only.

```bash
python src/mechloc/train_respalign.py --cohort P70 --finding cardi \
    --pairs registered_train_pairs.npz --out checkpoints/cardio_adapter.pt
```

Run once for `cardi` and once for `eff`; reuse the effusion adapter for atelectasis and edema. The archive must contain **training pairs only**, in their training-cache order:

- `f_photo`, `f_clean`: matching `(N,C,H,W)` raw frozen `model.features` tensors, without the final torchvision forward-path ReLU; `classifier_weight` `(2,C)` and `classifier_bias` `(2,)` from the matching frozen two-class head. The positive class is index 1.
- `H`: `(N,3,3)` digital-to-photo homographies at 224×224. The trainer bilinearly warps teacher CAMs and uses nearest-neighbor transport for the digital rectangle support prior (P70/R80).
- `support_photo` is required for CXP: supply the photograph-space MedSAM support masks in pair order. It is not used for P70/R80.
- `teacher_prob` `(N,)` can preserve teacher scores computed before cache quantization; `teacher_cam` `(N,224,224)` can supply the original registered targets, including the zero maps in the CXP training cache.

The objective uses 1.5× paired CAM MSE, positive-class probability MSE, outside-support activation and clean-CAM preservation. The 1.5 weight combines the upright (1.0) and reflected (0.5) CAM terms: the pointwise adapter and training CAM commute with horizontal feature flips, and jointly flipping the response and target preserves MSE. Training defaults to Adam, 40 epochs, batches of 32 and learning rate `1e-3`. The identity weight is 0 for cardiomegaly and 0.5 for effusion. The front-end training seed is fixed by default; the five-seed refinement protocol below does not refit the branches.

## EviRefine and threshold evaluation

```bash
python src/mechloc/prepare_evidence.py --samples evidence_train.csv \
    --maps training_maps.npz --out evidence_train.npz
python src/mechloc/train_refiner.py --samples evidence_train.csv \
    --features evidence_train.npz --out checkpoints/
python src/mechloc/evaluate_thresholds.py --samples heldout.csv \
    --maps heldout_maps.npz --checkpoint checkpoints/refiner_42.pt --out heldout_metrics.csv
```

The CSV uses `ds`, `finding`, `patient` (the grouping ID), `key` (photo ID), `gt` (JSON list of 224-grid pixel boxes with exclusive upper bounds), and `train` for fitting. The training archive uses `z` (87 raw descriptor values), `b_geo` and `b_resp` (normalized corner boxes). The evaluation archive uses `photo` (grayscale), `response` (frozen normalized inference map) and `b_geo`, in the archive’s `sample_ids` order. Use held-out records only for the scoring command. If the CSV includes `train`, the evaluator rejects training rows. Both entry points exclude and count records without a valid positive reference.

The refinement defaults are seeds 42, 7, 13, 17, 29; full-batch Adam; and three group-preserving folds for epoch selection. `--arm` selects `complete`, `without_appearance`, `without_response`, or `without_region` (removes regional statistics and pooled responses). Train an independent checkpoint for each ablation. The training entry point masks raw descriptors before fitting their standardization; `EviRefine` also masks removed standardized slots at inference. The `without_response` arm keeps the standardized GeoDistill coordinates and the base-box appearance.

Both commands take keyed caches. Each NPZ contains `sample_ids`, an `(N,3)`
Unicode array in `ds, key, finding` order; every payload array follows the
order of those NPZ keys. The readers match the CSV and NPZ by exact text keys,
independent of file order, and reject missing, extra, blank or duplicate keys.
The CLI preserves leading zeros in textual CSV identifiers. Training also
requires `patient` and `train`; the evaluator requires `gt` and rejects `train`
rows if a split column is present. For downstream pandas reads of exported
scores, explicitly set identity columns to string dtype as well.

`prepare_evidence.py` decodes response boxes at 0.45 and quantizes GeoDistill
boxes on the 224-pixel grid before using the same descriptor extraction as
threshold evaluation. Its output records `grid_size=224` and defaults to
`descriptor_version=integer-half-open-v2`; training validates those fields and
that the box endpoints lie on the pixel grid. Region masks and pooling crops
use the same integer half-open coordinates. Generate the evidence cache and
fit the refiner with this descriptor before evaluation. The evaluator requires
a matching checkpoint tag. The archived study used floating-point endpoints.
Integer bounds can shift a crop or mask by one pixel, so comparisons between
extractors require the same inputs and a separate evaluation.

The evaluator reruns response-box decoding, descriptor construction and refinement at each of the 19 decode thresholds (`0.05` to `0.95`). It reports per-photo fixed IoU, NCD and IoR at `0.45` plus O-IoU (maximum) and T-IoU (mean) over the sweep. IoU and IoR independently maximize overlap over valid reference boxes. NCD uses a highest-IoU reference, breaking ties by the smaller normalized center distance. `metrics.acc_curve` is a separate success curve over IoU decision thresholds for fixed predictions.

## GeoDistill fine-tuning

`fit_geodistill_control.py` fine-tunes the distilled box head on frozen
photograph features using the same source targets as EviRefine. CXP uses
transported teacher predictions. P70 and R80 use propagated expert boxes.
Epoch selection uses source-training groups.

```bash
python src/mechloc/fit_geodistill_control.py --samples p70_samples.csv \
    --features p70_frozen_features.npz --initial distilled_eff.pt \
    --finding eff --seed 42 --out eff_direct.pt
```

Supply all findings in the source manifest for group-fold allocation. The
keyed feature archive contains frozen final features (`f_photo`, NCHW).
Each fold starts from the same head. The median selected epoch across
three folds sets the duration of the final fit.

## Aggregation and intervals

For each setting, method and seed, use the same four steps throughout:

1. Average views within each group for each digital source and finding.
2. Average groups equally within each source and finding.
3. Average contributing source means equally for each finding.
4. Average the four findings equally.

For pooled five-setting results, average settings equally. The paired bootstrap
uses the same hierarchy for method differences and resamples groups within
each digital source. These reporting weights are separate from training weights.

Call `stats.aggregate` on a single setting/method/seed, with `key='patient'` if that column holds the grouping ID. Call `stats.paired_intervals` on one setting with `group='patient', photo='key'` to average seeds per photograph, match methods, and share bootstrap multiplicities across findings within each digital source. For Table 1, explicitly require all five seeds and all four findings. For example, concatenate both methods' per-photograph scores with `arm` and `seed` columns, then pass one setting:

```python
from mechloc.stats import aggregate, paired_intervals

# For a single method and seed:
mean_iou = aggregate(single_arm_seed, metric='iou45', key='patient',
                     expected_findings=['cardi', 'eff', 'atel', 'ede'])
# For both methods and all five seeds:
ci = paired_intervals(scores, ['iou45', 'o_iou', 't_iou', 'ncd', 'ior'],
                      full='EGRLoc', base='MedSAM+BoxReg', group='patient', photo='key',
                      strict_pairs=True, expected_seeds=[42, 7, 13, 17, 29],
                      expected_findings=['cardi', 'eff', 'atel', 'ede'])
```

Each expected seed must occur exactly once per photograph–finding–arm, with finite scores before averaging.

In exploratory partial data, the function warns about incomplete pairs and excludes unsupported cells consistently from point and interval; draws omitting an eligible cell are redrawn within that source.

## Data and license

See [data access and reference annotations](docs/data.md). Requests for the collected photographs are subject to authorization for the relevant source datasets and applicable provider terms. No research data or fitted checkpoints are redistributed in the public repository. The repository code is licensed under the [MIT License](LICENSE). This license does not grant rights to third-party datasets, photographs, or model weights.
