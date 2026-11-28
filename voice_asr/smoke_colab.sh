#!/bin/bash
# End-to-end Colab / local smoke script for SC-Loop-ASR:
# tests -> synth-smoke -> noisy-student distillation -> FP32/INT8 ONNX -> E2E VAD+ASR+Extraction pipeline.
set -ex
D=${1:-/content/voice_smoke}
rm -rf "$D"

pip -q install onnx onnxscript onnxruntime sentencepiece soundfile pytest

python -m pytest voice_asr/test_voice_asr.py -v

python -m voice_asr.distill synth-smoke --out "$D/data" --n-train 60 --n-val 15
python -m voice_asr.distill train --data "$D/data" --out "$D/ckpt" --preset tiny --epochs 12 --batch-size 8 --lr 3e-3
python -m voice_asr.export_onnx --ckpt "$D/ckpt" --out "$D/onnx" --bench-seconds 5.0
python -m voice_asr.distill eval --ckpt "$D/ckpt" --data "$D/data" --onnx "$D/onnx/model_int8.onnx"
python -m voice_asr.pipeline \
  --audio "$D/data/wavs/val_0000.wav" \
  --ckpt "$D/ckpt" \
  --onnx "$D/onnx/model_int8.onnx" \
  --out "$D/result.json"

ls -lh "$D/onnx"
cat "$D/result.json"
echo VOICE_SMOKE_DONE
