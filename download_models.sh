#!/bin/bash
# Downloads the model files for the PinkCherry LTX-2.3 I2V workflow.
# Idempotent: files that already exist are skipped.
# Total ~43.5GB, baked into the image by the Dockerfile.
# (The 1.0GB spatial upscaler is no longer used: the face-preserving
# single-stage workflow has no upscale/refine pass.)
set -e

M=/comfyui/models
mkdir -p "$M/checkpoints" "$M/text_encoders" "$M/loras"

dl() {
  # $1 = url, $2 = destination
  if [ ! -f "$2" ]; then
    echo "Downloading $2"
    wget -q -O "$2.part" "$1" && mv "$2.part" "$2"
  else
    echo "Already present: $2"
  fi
}

# SexGod1979 PinkCherry v1.8, FP8 scaled (full checkpoint: transformer + VAEs), ~27.6GB
dl "https://huggingface.co/SexGod1979/PinkCherry_NSFW_LTX23/resolve/main/v1.8/PinkCherry_FineTune_fp8scaled_v1_8_LTX23.safetensors" \
   "$M/checkpoints/PinkCherry_FineTune_fp8scaled_v1_8_LTX23.safetensors"

# Heretic (uncensored) Gemma 3 12B text encoder for LTX-2.3, FP8, ~13.2GB
dl "https://huggingface.co/DreamFast/gemma-3-12b-it-heretic-v2/resolve/main/comfyui/gemma-3-12b-it-heretic-v2_fp8_e4m3fn.safetensors" \
   "$M/text_encoders/gemma-3-12b-it-heretic-v2_fp8_e4m3fn.safetensors"

# Official LTX-2.3 distilled LoRA, dynamic-rank bf16 version (Kijai repack), ~2.7GB
# Applied at strength 0.6 per the PinkCherry recipe.
dl "https://huggingface.co/Kijai/LTX2.3_comfy/resolve/main/loras/ltx-2.3-22b-distilled-1.1_lora-dynamic_fro09_avg_rank_111_bf16.safetensors" \
   "$M/loras/ltx-2.3-22b-distilled-1.1_lora-dynamic_fro09_avg_rank_111_bf16.safetensors"

echo "All models ready."
