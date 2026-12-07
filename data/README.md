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

## Clean seven-class dataset

Create `data/processed/` from the original split folders without moving images between splits:

```powershell
python scripts/prepare_data.py
```

The script drops `sunglass` annotations and merges `pants`, `shorts`, and `skirt` into `bottom`. The resulting classes are `bag`, `bottom`, `dress`, `hat`, `shoes`, `outer`, and `top`; images with no remaining objects are omitted. The generated dataset config is `data/processed/data.yaml`, and the processed files are excluded from Git.

Train the clean seven-class model with the default YOLO11n weights, or select YOLO11s:

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe train.py --weights yolo11s.pt
```

Training automatically selects CUDA, Apple MPS, or CPU, in that order. Results are written to `runs/detect/clean7-yolo11/`.

## Baseline training

The project uses YOLO11n initialized from pretrained weights. On Windows, create an isolated environment and install the CUDA 12.8 dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run a short smoke test first, then the baseline training:

```powershell
.\.venv\Scripts\python.exe train.py --data data/raw/data.yaml --epochs 1 --fraction 0.01 --name smoke-test
.\.venv\Scripts\python.exe train.py --data data/raw/data.yaml --epochs 30 --name baseline-yolo11n
```

After training, evaluate the best checkpoint once on the held-out test split:

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

To preview detections on an image:

```powershell
.\.venv\Scripts\python.exe predict.py --source data/raw/test/images/42_jpg.rf.7f88a378498499d0505e27c93c8b0dde.jpg
```

Training and evaluation outputs are written to `runs/detect/`, and prediction images to `runs/predict/`; all are excluded from Git. The first training run downloads the pretrained `yolo11n.pt` weights.

## Baseline test results

YOLO11n trained for 30 epochs at 640 px with batch size 8. On the held-out test set (268 images, 1,046 objects), it achieved precision **0.799**, recall **0.767**, mAP50 **0.794**, and mAP50-95 **0.548**.

| Class | Recall | mAP50 |
| --- | ---: | ---: |
| bag | 0.773 | 0.807 |
| dress | 0.852 | 0.833 |
| hat | 0.829 | 0.844 |
| jacket | 0.841 | 0.853 |
| pants | 0.908 | 0.938 |
| shirt | 0.794 | 0.834 |
| shoe | 0.824 | 0.860 |
| shorts | 0.843 | 0.738 |
| skirt | 0.843 | 0.901 |
| sunglass | 0.167 | 0.333 |

`sunglass` is the clearest weakness; review its annotations and add representative training examples before attempting class balancing or stronger augmentation. These are baseline metrics, not a tuned final model.
