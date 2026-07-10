### BASELINE INFERENCE
```
python batch_baseline_inference.py \
    --kitti-root data/kitti/2011_09_26 \
    --config configs/3dssd/3dssd_4x4_kitti-3d-car.py \
    --checkpoint configs/3dssd/3dssd_4x4_kitti-3d-car_20210818_203828-b89c8fc4.pth \
    --out-dir baseline_results --overwrite
```

### WARM D-FPS INFERENCE
```
python warm_baseline_inference.py \
    --kitti-root data/kitti/2011_09_26 \
    --config configs/3dssd/3dssd_4x4_kitti-3d-car.py \
    --checkpoint configs/3dssd/3dssd_4x4_kitti-3d-car_20210818_203828-b89c8fc4.pth \
    --out-dir warm_results --overwrite
```

### COMPARE RESULT COMMAND
```
python compare_results.py --baseline-dir baseline_results --warm-dir warm_results
```

### CURRENT OUTPUT OF THE "COMPARE RESULT" COMMAND
```
Common frames: 2154 (baseline-only: 0, warm-only: 0)

--- ALL frames (2154 frames) ---
  baseline dets: 209547   warm dets: 209607
  recall (matched/base):    0.351
  precision (matched/warm): 0.351
  matched IoU:        mean=0.773  min=0.500
  matched score diff: mean=0.0133  max=0.7293
  matched center dist (m): mean=0.210  max=1.353
  inference_s: baseline=0.0854  warm=2.2862  speedup=-2576.2%

--- COLD frames (warm-run) (10 frames) ---
  baseline dets: 958   warm dets: 958
  recall (matched/base):    1.000
  precision (matched/warm): 1.000
  matched IoU:        mean=1.000  min=1.000
  matched score diff: mean=0.0000  max=0.0000
  matched center dist (m): mean=0.000  max=0.000
  inference_s: baseline=0.0873  warm=0.1624  speedup=-86.1%

--- WARM frames (warm-run) (2144 frames) ---
  baseline dets: 208589   warm dets: 208649
  recall (matched/base):    0.348
  precision (matched/warm): 0.348
  matched IoU:        mean=0.770  min=0.500
  matched score diff: mean=0.0135  max=0.7293
  matched center dist (m): mean=0.213  max=1.353
  inference_s: baseline=0.0854  warm=2.2961  speedup=-2588.1%

--- Retention vs. agreement (2144 warm frames w/ baseline dets) ---
  kept_fraction (prev-frame samples surviving validity check): mean=0.720  min=0.501  max=0.882
  correlation(kept_fraction, per-frame recall): -0.416
    Q1 kept_fraction 0.501-0.651 (n=536): mean recall=0.411
    Q2 kept_fraction 0.651-0.714 (n=536): mean recall=0.351
    Q3 kept_fraction 0.714-0.801 (n=536): mean recall=0.333
    Q4 kept_fraction 0.801-0.882 (n=536): mean recall=0.306
```