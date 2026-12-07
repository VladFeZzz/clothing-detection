# Dataset

The raw dataset is downloaded from [Roboflow Universe](https://universe.roboflow.com/object-detection-bounding-box-fg9op/clothing-detection-scn9m/dataset/1).
It contains 4,061 images with YOLO-format bounding-box annotations and is licensed under CC BY 4.0. Keep the attribution files in `data/raw/` when sharing the project.

## Splits

| Split | Images | Share |
| --- | ---: | ---: |
| Train | 3,257 | 80.2% |
| Validation | 536 | 13.2% |
| Test | 268 | 6.6% |

The original Roboflow split is retained. Dataset paths and class names are defined in [`raw/data.yaml`](raw/data.yaml).

## Class distribution

Class IDs follow the order in `data.yaml`. Counts below are annotated object instances, not image counts.

| ID | Class | Train | Validation | Test | Total |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | bag | 1,760 | 292 | 154 | 2,206 |
| 1 | dress | 846 | 136 | 54 | 1,036 |
| 2 | hat | 402 | 86 | 35 | 523 |
| 3 | jacket | 1,131 | 201 | 107 | 1,439 |
| 4 | pants | 736 | 122 | 70 | 928 |
| 5 | shirt | 2,259 | 357 | 194 | 2,810 |
| 6 | shoe | 3,166 | 519 | 256 | 3,941 |
| 7 | shorts | 593 | 113 | 47 | 753 |
| 8 | skirt | 1,096 | 164 | 93 | 1,353 |
| 9 | sunglass | 534 | 84 | 36 | 654 |

The least frequent class (`hat`) has about 7.5 times fewer annotations than the most frequent class (`shoe`); keep this imbalance in mind when evaluating per-class metrics.

## Data checks

- Every image has a matching label file, and every label file matches an image.
- No empty label files or malformed YOLO annotation rows were found.
- No images sharing the same source filename stem occur across different splits.
