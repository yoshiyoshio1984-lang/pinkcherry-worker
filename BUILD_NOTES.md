# pinkcherry-worker (TEST)

RunPod serverless worker: PinkCherry LTX-2.3 v1.8 (SexGod1979 NSFW
fine-tune of LTX-2.3) via ComfyUI, built to A/B against ltx-eros-worker
(10Eros) with the same app JSON contract.

## Recipe (author's v1.8 workflow, core nodes only)
- Checkpoint: PinkCherry_FineTune_fp8scaled_v1_8_LTX23.safetensors (27.6GB)
- Text encoder: DreamFast Heretic Gemma 3 12B FP8 (13.2GB)
- Distilled LoRA: official LTX-2.3 distilled 1.1, dynamic-rank bf16
  (Kijai repack, 2.7GB) at strength 0.6 via LoraLoaderModelOnly
- Two-stage sampling, cfg 1.0 (CFGGuider):
  stage 1 at half res, euler_ancestral_cfg_pp, author sigma curve (19 steps);
  latent upscale x2 (ltx-2.3-spatial-upscaler-x2-1.1, 1.0GB);
  stage 2 euler_cfg_pp, sigmas 0.85/0.725/0.4219/0
- Skipped vs author workflow: LTX2_NAG and ChunkFeedForward (custom nodes),
  prompt enhancer, tiled decode.

## Notes
- Total baked models ~44.5GB; RunPod build limit is 30 min (the 46GB
  10Eros image took ~26 min), so the build is expected to be tight.
- If ComfyUI rejects the *_cfg_pp sampler names, fall back to
  euler_ancestral / euler and LTXVScheduler.
- If the FP8 checkpoint turns out to lack VAEs, add the standalone
  LTX23 video/audio VAE files and load them via VAELoader /
  LTXVAudioVAELoader instead of the checkpoint outputs.

- Build retry 2026-12-05: rebuild of the face-preserving single-stage worker (previous two builds hit the 30-min limit).
