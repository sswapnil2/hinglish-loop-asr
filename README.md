# Hinglish `< 100 MB` Loop ASR (`hinglish-loop-asr`)

Offline, data-sovereign speech-to-text architectures for Hinglish and Indian English meetings under a strict `< 100 MB` footprint:

- **Track B (`LoopedWhisper`, `voice_asr/loop_whisper.py`, `voice_asr/distill_hinglish.py`, `voice_asr/experiment_hinglish.py`):** Pruned + damp-gated looped Whisper student checkpoints (`distil-loop-small`, `small-under100mb`) packed to Q4 `safetensors` (`< 100 MB`), with Colab experiment runner [`colab/distill_hinglish_loop_whisper.ipynb`](colab/distill_hinglish_loop_whisper.ipynb).
- **Track A (`SC-Loop-ASR`, `voice_asr/model.py`, `voice_asr/distill.py`, `voice_asr/export_onnx.py`, `voice_asr/pipeline.py`):** Self-Conditioned Looped Conformer-CTC with dynamic INT8 ONNX export and offline VAD + summary/reminder/entity post-processing, with Colab notebook [`colab/train_loop_asr.ipynb`](colab/train_loop_asr.ipynb).

See [`voice_asr/README.md`](voice_asr/README.md) for architecture details and local CLI quickstarts.

## Run Tests

```bash
pytest voice_asr/ -v
```
