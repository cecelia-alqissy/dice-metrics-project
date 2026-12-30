# Mini-Project 10: What does a Dice score actually see?

This project tests how the Dice score reacts to different kinds of segmentation errors, and compares it with IoU, the Hausdorff distance (HD95 and HDmax) and the relative volume error (RVE).

Two reference masks are built from a real head-CT volume (`brain.tiff`, the `brain` sample from scikit-image, 10 × 256 × 256):

- **Large structure:** the intracranial region (187,905 voxels), from a three-class multi-Otsu threshold and per-slice cleaning.
- **Small structure:** a synthetic ellipsoid lesion inside it (343 voxels).

Five controlled errors are then applied to both masks: dilate by 1 voxel, erode by 1 voxel, shift by 2 voxels, delete the middle slice, and add a small false-positive blob far from the target.

## Contents

| File | What it is |
|---|---|
| `report/MiniProject10_Report.pdf` | The full report |
| `analysis.py` | The code: builds the masks, applies the errors, computes the metrics and draws all figures |
| `brain.tiff` | The input CT volume |
| `results/` | The figures and `metrics_table.csv` produced by the code |
| `requirements.txt` | Python packages needed |

## How to run

```bash
pip install -r requirements.txt
python analysis.py
```

Run it from this folder. All figures and the table are written to `./out`.

## Results

| Error | Structure | Dice | IoU | HD95 | HDmax | RVE |
|---|---|---|---|---|---|---|
| Dilate 1 voxel | Large | 0.983 | 0.967 | 1 | 4 | +3.4% |
| Dilate 1 voxel | Small | 0.868 | 0.767 | 1 | 1 | +30.3% |
| Erode 1 voxel | Large | 0.983 | 0.966 | 1 | 1.41 | −3.4% |
| Erode 1 voxel | Small | 0.845 | 0.732 | 1 | 1 | −26.8% |
| Shift 2 voxels | Large | 0.973 | 0.948 | 1.41 | 2 | 0% |
| Shift 2 voxels | Small | 0.790 | 0.653 | 1.41 | 2 | 0% |
| Delete middle slice | Large | 0.945 | 0.896 | 4 | 4 | −10.4% |
| Delete middle slice | Small | 0.723 | 0.566 | 1.73 | 2.24 | −43.4% |
| Far false-positive blob | Large | 0.9999 | 0.9999 | 0 | 81.99 | +0.01% |
| Far false-positive blob | Small | 0.962 | 0.927 | 192.21 | 193.72 | +7.9% |

Distances are in voxels.

## Main finding

Dice measures overlap relative to the size of the structure. The same one-voxel error costs the large structure almost nothing but costs the small lesion more than 13 points, and a false detection far from the target barely changes Dice at all. Dice should therefore be reported together with a distance metric such as HD95, and per structure size.
