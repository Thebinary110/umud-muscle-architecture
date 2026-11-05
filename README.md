# UMUD muscle architecture: segmentation-to-geometry pipeline

Own training and bridging code for the UMUD ultrasound challenge (pennation angle PA, fascicle length FL and
muscle thickness MT from B-mode images; metric = mean(MAE_PA/6, MAE_FL/12, MAE_MT/3), lower is better).

## Architecture

```
competition masks (apo 1,048 pairs, fasc 2,761 pairs; 670 exact duplicates removed by md5 of image+mask bytes)
        |
        v
train_seg.py  -- 5-fold U-Nets per mask kind, same RandomState(42) permutation for every run
        |        aponeurosis : resnet34 (+ resnext50_32x4d, tu-convnext_small variants), 40 epochs
        |        fascicle    : resnet34, resnext50_32x4d, tu-convnext_small, 30 epochs
        |        512x768 letterbox, hflip + flips/affine/brightness augmentation, bf16 autocast,
        |        BCE(pos_weight 3 apo / 2 fasc) + dice, OneCycle, grad clip 5, per-epoch resumable checkpoints
        |
        +--> runs/<name>/oof/<image>.png        out-of-fold probability maps (every training image)
        +--> runs/<name>/test/<image_id>.png    test maps = mean over the 5 fold models, hflip + multi-scale TTA,
        |                                        on the B-mode crop found by the per-device scale-bar parser
        +--> runs/<name>/crops.csv              image_id, px_per_mm, crop box, device family
        |
        v
maps_bridge.py  -- repo-layout bridge
        |   test : probs/<id>_apo.png + probs/<id>_fasc.png (fascicle = mean of the chosen runs) + crops.csv
        |   val  : the held-out split used by the offline harness (apo 87 / fasc 174 images) with the ground-truth
        |          masks on the same crop, so map quality is scored as geometry error against expert masks
        v
geometry (external package, not included here): aponeurosis bands -> MT; fascicle line extraction and
extrapolation to the aponeuroses -> PA, FL; per-image feature table -> pipeline CSV (a5 config)
        |
        v
levelmatch.py  -- level-matched swap of the pipeline into the current best blend
        |   cmd     : prints the exact blend command with the new pipeline/features and merged corrections
        |   measure : per-device-family median shift vs the best submission (PA deg, FL ratio, MT mm); two passes
        |             converge to zero residual shift, so a card tests row quality, not device levels
        |   compare : new pipeline vs the previous pipeline and the public reference, within-family correlations
        v
single-factor cards: full swap, PA-only / FL-only / MT-only hybrids, 50/50 average  (each with a pre-registered prediction)
```

## Offline harness results (debiased per device family, held-out expert masks)

| set | target | this code | previous production |
|---|---|---|---|
| aponeurosis split (86 rows) | MT | 0.152 mm | 0.316 mm |
| fascicle split (166 rows) | FL, resnet34 | 3.27 mm | 4.38 mm |
| fascicle split (166 rows) | PA, resnet34 | 0.78 deg | 0.74 deg |

Fold Dice: aponeurosis resnet34 0.813 / 0.826 / 0.834 / 0.837 / 0.824; fascicle resnet34 0.300-0.306,
resnext50 0.300-0.309, convnext_small 0.305-0.310 (fascicle labels are sparse lines, so ~0.30 is the ceiling).

First public-leaderboard card (full pipeline swap, level-matched): 0.20178 vs 0.19864 for the blend it replaced.
The public board is about a quarter of the test rows and the previous line was tuned against it, so per-target
cards are used to learn which target transfers before anything else is changed.

## Layout

- `train_seg.py` trainer (`--kind apo|fasc --encoder ... --epochs N --out runs/<name>`; `--only-folds`, `--no-test`, `--dry-run`)
- `maps_bridge.py` run dirs -> repo map layout (`test`, `val`)
- `levelmatch.py` two-pass level matching driver (`cmd`, `measure`, `compare`)
- `scripts/run_train.sh`, `scripts/umud_cron.sh` guarded, resumable launcher + cron supervisor (reboot-proof)
- `alpha/` remote-box helpers: `alpha.py` (run a command over SSH), `alpha_put.py` / `alpha_get.py` (SFTP, resumable,
  size+mtime check), `run_alpha*.sh` training plans. Host, user and password come only from `ALPHA_HOST`,
  `ALPHA_USER`, `ALPHA_PW` environment variables; nothing is written to disk.

Data, weights, maps and submissions are not part of the repository (`.gitignore`).
