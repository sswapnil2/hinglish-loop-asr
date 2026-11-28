# SC-Loop-ASR (`voice_asr`): Self-Conditioned Looped Conformer-CTC for On-Device Indian Voice

An offline, data-sovereign alternative to Whisper designed for low-end devices and Indian code-switched speech (Hinglish + English + Devanagari). Everything runs locally on-device—from VAD and INT8 ONNX speech recognition to summary, reminder, and entity extraction.

---

## 1. Architecture & Math (`SCLoopConformerCTC`)

Instead of Whisper's 30-second padded Encoder-Decoder (which hallucinates during silence and struggles with code-switching), `SC-Loop-ASR` uses a **25 Hz CTC Conformer** with **GLM-5.4-style Damp-Gated Layer Looping** and **Self-Conditioned CTC feedback**:

```text
16 kHz Audio -> 80-bin Log-Mel (100 Hz) -> 4x Conv2D Stem (25 Hz)
  -> Prelude (unshared Conformer blocks)
  -> LoopCore (shared Conformer blocks, executed K=3 times):
       u_k = x_{k-1} + step_embed[k-1]
       h_k = LoopCore(u_k)
       beta_k = sigmoid(Linear_k(RMSNorm(x_{k-1})))         # GLM-5.4 Damp Gate
       x_tilde_k = x_{k-1} + beta_k * (h_k - x_{k-1})       # Progressive update
       z_k = ctc_head(RMSNorm(x_tilde_k))                   # Pass-k draft logits
       x_k = x_tilde_k + alpha_k * feedback_proj(softmax(z_k))  # Self-correction feedback
  -> Coda (unshared Conformer blocks)
  -> Final CTC Logits
```

### Why This Works for Low-End Voice
1. **Self-Correction Across Passes:** Pass 1 emits a rough phonetic draft; `feedback_proj(softmax(z_1))` feeds the entire draft transcript probability sequence back into Pass 2/3 so self-attention and depthwise convolutions can resolve ambiguities (e.g., `"kal 5 baje"` vs `"call 5"`).
2. **Damp Gates Prevent Norm Explosion:** Biased linearly from `-1.5` (conservative Pass 1) to `+1.5` (full refinement Pass $K$), matching GLM-5.4's progressive residual updates.
3. **Zero BatchNorm / Complex Ops:** Uses `LayerNorm` + `RMSNorm` + real-valued 1D RoPE so variable-length dynamic ONNX export and `batch=1` mobile inference stay exact.
4. **Noisy-Student Distillation:** Trained with deep-supervised CTC loss across all passes + cross-pass KL self-distillation (`final -> pass_k`) on audio corrupted with 50 Hz ceiling-fan hum, room noise, phone-mic low-pass roll-off, and SpecAugment.

---

## 2. Model Presets

| Preset | `d_model` | Physical Layers | Effective Layers ($K=3$) | Physical Params | Equivalent Unshared | Param Savings | Est. INT8 Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tiny` | 160 | 5 (`1+3+1`) | 11 (`1+3*3+1`) | ~3.0M | ~6.4M | ~53% | ~3.0 MB |
| `edge` | 256 | 8 (`2+4+2`) | 16 (`2+3*4+2`) | ~10.4M | ~20.4M | ~49% | ~10.4 MB |
| `base` | 384 | 8 (`2+4+2`) | 16 (`2+3*4+2`) | ~23.0M | ~45.3M | ~49% | ~23.0 MB |

---

## 3. Quickstart

### Local Smoke Run (with ONNX INT8 export)
```bash
uv run --with onnx --with onnxscript pytest voice_asr/test_voice_asr.py -v

uv run --with onnx --with onnxscript python -m voice_asr.distill synth-smoke --out /tmp/voice/data --n-train 60 --n-val 15
uv run --with onnx --with onnxscript python -m voice_asr.distill train --data /tmp/voice/data --out /tmp/voice/ckpt --preset tiny --epochs 12 --batch-size 8 --lr 3e-3
uv run --with onnx --with onnxscript python -m voice_asr.export_onnx --ckpt /tmp/voice/ckpt --out /tmp/voice/onnx
uv run --with onnx --with onnxscript python -m voice_asr.pipeline --audio /tmp/voice/data/wavs/val_0000.wav --ckpt /tmp/voice/ckpt --onnx /tmp/voice/onnx/model_int8.onnx --out /tmp/voice/result.json
```

### Google Colab Pro (Real Indian Speech Distillation)
Open [`colab/train_loop_asr.ipynb`](../colab/train_loop_asr.ipynb) on a T4/L4/A100 GPU, set `USE_REAL_TEACHER = True` to pseudo-label `ai4bharat/IndicVoices` (or your own `.wav` directory) with `openai/whisper-large-v3-turbo`, and train the `edge` preset.

---

## 4. Track B: `< 100 MB` Pruned & Looped Whisper for Hinglish (`LoopedWhisper`)

To keep Whisper's 680K-hour acoustic knowledge while shrinking under 100 MB for Hinglish meetings:

1. **Prune + Damp-Gated Loop (`voice_asr/loop_whisper.py`):**
   - `small-under100mb`: Prunes `openai/whisper-small` (`12/12` layers, 244M) to `5` physical encoder layers looped `3×` (`11` effective) + `3` physical decoder layers looped `3×` (`5` effective), with GLM-5.4 `WhisperDampGate` + rank-16 `PassLoRAAdapter` + virtualized `EncoderDecoderCache` (`model.generate()` compatible).
   - Built-in packed **INT4 (`model_q4.safetensors`)** + INT8 tied embeddings → **~79 MB** (`< 100 MB`), or `base-under50mb` → **~48 MB INT8 / ~32 MB INT4**.
2. **Hinglish Teacher Distillation (`voice_asr/distill_hinglish.py`):**
   - Distills from `hinglish-asr-dataset/whisper-large-v3-hinglish-v2` on `hinglish-asr-dataset/hinglish-asr` with CE + token KL + encoder alignment + `IndianAudioAugmentor`.
   - Open [`colab/distill_hinglish_loop_whisper.ipynb`](../colab/distill_hinglish_loop_whisper.ipynb) on Colab Pro, or run a fast offline CPU smoke test:
     ```bash
     uv run python -m voice_asr.distill_hinglish --smoke --out /tmp/hinglish_smoke
     ```
