# Cohorts, registration and redistributed artifacts

## Digital sources

* **CheXpert Small** provides the finding-specific DenseNet-121 initializations.
* **CheXphoto** provides paired digital and smartphone photographs, used as the CXP cohort.
* **CheXlocalize** provides the expert localization annotations on the corresponding digital radiographs.
* **VinDr-CXR** provides a second digital source for the P70 and R80 photographs.

All four are obtained from their original providers under their access conditions. Requests
for the P70/R80 photographs are subject to approval, applicable data-use terms and
evidence that the requester is authorized to access the relevant source datasets.

## Collected photograph cohorts

We captured 1,398 photographs paired with displayed digital chest radiographs.
After registration quality control, the analysis included 1,334 photographs
of 526 distinct digital radiographs.

| Cohort | CheXpert/CheXlocalize | VinDr-CXR | Photographs |
|---|---:|---:|---:|
| P70 (HUAWEI Pura 70 Pro) | 467 | 467 | 934 |
| R80 (REDMI K80) | 284 | 116 | 400 |
| Total | 751 | 583 | 1,334 |

The three cohorts were constructed without shared patients or digital radiographs.
Repeated views stay together by patient for CheXpert and by source image for
VinDr-CXR. SIFT correspondences and a robust homography map annotations to
the 224 × 224 photograph grid.

## Reference boxes

P0 (CheXpert/CheXlocalize) masks and P1 (VinDr) boxes are propagated through the registered
homography and are therefore photograph-space *reference annotations*, not independent manual
drawings in photograph space. The P70 reader study also evaluates localization against independently drawn boxes.

## What this repository redistributes

The public repository distributes code. Images, pair manifests, homographies, per-record
descriptors, predictions and study checkpoints are not included.
