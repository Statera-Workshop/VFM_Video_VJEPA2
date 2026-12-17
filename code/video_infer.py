"""
S-inference of V-JEPA 2 (08 Advanced World Models / Predictive_Representation), public weights via transformers.

Clips: Moving-FL36 (wm_moving.py data, both objects passive), 16 frames of 64 px, upsampled to 256 px, 200 test
sequences (seed 777). The encoder embeds the first 8 frames (query) and the last 8 frames (gallery) of each sequence
(mean of the encoder tokens). Output check: finite features of the expected size. Quality check: clip retrieval
recall@1 (query -> gallery of the same sequence among 200; chance 0.005); reference: mean-frame pixels.
Pass: completed and recall@1 >= 0.10.
"""

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

import p2common as P
import wm_moving as W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default="facebook/vjepa2-vitl-fpc64-256")
    ap.add_argument("--item", default="V_JEPA2")
    ap.add_argument("--name", required=True)
    ap.add_argument("--seqs", type=int, default=200)
    a = ap.parse_args()

    def body(job):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            import transformers
            from transformers import AutoModel
            try:
                model = AutoModel.from_pretrained(a.hf, dtype=torch.float16)
            except TypeError:
                model = AutoModel.from_pretrained(a.hf, torch_dtype=torch.float16)
            model = model.to(dev).eval()
        except Exception as e:      # noqa: BLE001
            job.extra(item=a.item, error=f"{type(e).__name__}: {str(e)[:300]}")
            job.finish(None, "blocked", "download_or_load")
            return
        W.T = 16
        ds = W.MovingFL36(W.glyph_bank("test", 600), a.seqs, False, passive=True)
        clips = torch.stack([ds[i][0] for i in range(len(ds))])          # [N, 16, 1, 64, 64]
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)

        def embed(x):                                                     # x [n, 8, 1, 64, 64] in 0..1
            out = []
            for i in range(0, len(x), 8):
                v = x[i:i + 8].repeat(1, 1, 3, 1, 1)
                n, t = v.shape[:2]
                v = F.interpolate(v.flatten(0, 1), size=(256, 256), mode="bilinear", align_corners=False)
                v = ((v.view(n, t, 3, 256, 256) - mean) / std).to(dev, torch.float16)
                with torch.no_grad():
                    if hasattr(model, "get_vision_features"):
                        h = model.get_vision_features(pixel_values_videos=v)
                    else:
                        h = model(pixel_values_videos=v).last_hidden_state
                out.append(h.float().mean(1).cpu())
            return torch.cat(out)
        t0 = time.time()
        q, g = embed(clips[:, :8]), embed(clips[:, 8:])
        sec = time.time() - t0
        finite = bool(torch.isfinite(q).all() and torch.isfinite(g).all())
        r1 = (F.normalize(q, dim=1) @ F.normalize(g, dim=1).T).argmax(1).eq(torch.arange(len(q))).float().mean().item()
        pq, pg = clips[:, :8].mean(1).flatten(1), clips[:, 8:].mean(1).flatten(1)
        pr1 = (F.normalize(pq - pq.mean(1, keepdim=True), dim=1) @ F.normalize(pg - pg.mean(1, keepdim=True), dim=1).T
               ).argmax(1).eq(torch.arange(len(q))).float().mean().item()
        job.extra(item=a.item, hf=a.hf, transformers=transformers.__version__, feat_dim=q.shape[1], finite=finite,
                  sequences=len(q), pixel_recall1=round(pr1, 4), sec_per_clip=round(sec / (2 * len(q)), 4))
        if not finite:
            job.finish(r1, "fail", "non_finite_features")
            return
        job.finish(r1)

    P.run_guarded(lambda: P.Job(a.name, "VFM", "S-infer", "clip_recall1_MovingFL36", baseline=1 / 200,
                                criteria={"metric_min": 0.10}), body)


if __name__ == "__main__":
    main()
