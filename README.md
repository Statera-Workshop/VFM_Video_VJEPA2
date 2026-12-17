# VFM_Video_VJEPA2

**Phase 2 item `V_JEPA2` - S-verification (works + converges on simple data) on FashionLetters36**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled FL36 data; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| V_JEPA2 | M03 representation.feature_embedding | none here (public pretrained weights) | inference only | pass | 0.590 (1 seed) |

## Method

Frozen V-JEPA 2 ViT-L (facebook/vjepa2-vitl-fpc64-256) embeds the first and the last 8 frames of each clip; recall@1 of retrieving the same sequence among 200; reference: mean-frame pixels.

Paper: Assran et al., V-JEPA 2 (arXiv:2506.09985)

## Results (Moving-FL36 clips, 16 frames, 200 test sequences)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| vid_vjepa2 | 777 | pass | clip_recall1_MovingFL36 | 0.590 | - -> - | 0.01 | pixel_recall1=0.040, feat_dim=1024, peak_vram_gb=0.840 |

S verdict rule (S-infer / S-run): loads, runs on every sample with finite output, and the value is at least the job's minimum (stored in `results/<run>/result.json`); nothing is trained.

## Weights (Release v1.0)

No trained weights: the public pretrained weights named under Method are downloaded at run time and are not redistributed here.

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
python video_infer.py --name vid_vjepa2
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. Detector, data, loss, post-processing and mAP50 come unchanged from Statera-Workshop/OD_Image_1-Stage_CenterNet (commit f323948); `code/` adds only the method and the per-step loss log.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- FL36 is synthetic and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
