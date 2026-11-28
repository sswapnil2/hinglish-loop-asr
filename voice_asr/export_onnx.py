"""Export SCLoopConformerCTC to dynamic-length ONNX FP32 + INT8 and benchmark CPU RTF."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from voice_asr.model import ONNXLoopASRWrapper, SCLoopConformerCTC, SCLoopConformerConfig
from voice_asr.tokenizer import load_tokenizer


def _export_fp32_onnx(
    wrapper: ONNXLoopASRWrapper,
    mel: torch.Tensor,
    mel_lengths: torch.Tensor,
    fp32_path: Path,
) -> None:
    """Export wrapper to FP32 ONNX with dynamic batch and time axes."""
    export_kwargs: dict[str, Any] = {
        "input_names": ["mel", "mel_lengths"],
        "output_names": ["final_logits", "pass_logits", "out_lengths"],
        "dynamic_axes": {
            "mel": {0: "batch", 1: "time"},
            "mel_lengths": {0: "batch"},
            "final_logits": {0: "batch", 1: "out_time"},
            "pass_logits": {1: "batch", 2: "out_time"},
            "out_lengths": {0: "batch"},
        },
        "opset_version": 17,
    }
    try:
        torch.onnx.export(wrapper, (mel, mel_lengths), str(fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, (mel, mel_lengths), str(fp32_path), **export_kwargs)
    except Exception:
        # Fallback to PyTorch dynamo ONNX exporter if legacy TorchScript fails
        torch.onnx.export(
            wrapper,
            (mel, mel_lengths),
            str(fp32_path),
            input_names=["mel", "mel_lengths"],
            output_names=["final_logits", "pass_logits", "out_lengths"],
            dynamo=True,
        )


def _quantize_int8(fp32_path: Path, int8_path: Path) -> None:
    """Dynamically quantize FP32 ONNX weights to INT8 (QUInt8)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    try:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
        )
        # Verify ORT CPUExecutionProvider can instantiate the quantized graph
        import onnxruntime as ort

        ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    except Exception:
        # Fallback: quantize MatMul/Gemm only (avoids ConvInteger quirks on some CPUs)
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QUInt8,
        )


def export_and_benchmark(
    ckpt_dir: str | Path,
    out_dir: str | Path,
    bench_seconds: float = 5.0,
    bench_iters: int = 10,
) -> dict[str, Any]:
    """Export a trained checkpoint to FP32 + INT8 ONNX, verify parity, and benchmark CPU RTF."""
    import onnxruntime as ort

    ckpt_root = Path(ckpt_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    config = SCLoopConformerConfig.load(ckpt_root / "config.json")
    tokenizer = load_tokenizer(ckpt_root / "tokenizer.json")
    model = SCLoopConformerCTC(config)
    ckpt = torch.load(ckpt_root / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    wrapper = ONNXLoopASRWrapper(model).eval()
    dummy_mel = torch.randn(1, 200, config.n_mels, dtype=torch.float32)
    dummy_len = torch.tensor([200], dtype=torch.long)

    fp32_path = out_root / "model_fp32.onnx"
    int8_path = out_root / "model_int8.onnx"
    _export_fp32_onnx(wrapper, dummy_mel, dummy_len, fp32_path)
    _quantize_int8(fp32_path, int8_path)

    # Parity check on a different odd-length utterance (T = 253)
    test_mel = torch.randn(1, 253, config.n_mels, dtype=torch.float32)
    test_len = torch.tensor([253], dtype=torch.long)
    with torch.no_grad():
        pt_final, pt_passes, pt_out_len = wrapper(test_mel, test_len)

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    ort_inputs = {
        "mel": test_mel.numpy(),
        "mel_lengths": test_len.numpy().astype(np.int64),
    }
    fp32_final, _, fp32_out_len = sess_fp32.run(None, ort_inputs)
    int8_final, _, int8_out_len = sess_int8.run(None, ort_inputs)

    pt_vec = pt_final.reshape(-1)
    fp32_vec = torch.from_numpy(fp32_final).reshape(-1)
    int8_vec = torch.from_numpy(int8_final).reshape(-1)

    fp32_cos = float(F.cosine_similarity(pt_vec.unsqueeze(0), fp32_vec.unsqueeze(0)).item())
    int8_cos = float(F.cosine_similarity(pt_vec.unsqueeze(0), int8_vec.unsqueeze(0)).item())
    fp32_max_diff = float((pt_vec - fp32_vec).abs().max().item())

    pt_text = tokenizer.ctc_greedy_decode(pt_final, pt_out_len)[0]
    fp32_text = tokenizer.ctc_greedy_decode(fp32_final, fp32_out_len)[0]
    int8_text = tokenizer.ctc_greedy_decode(int8_final, int8_out_len)[0]

    # CPU latency benchmark on bench_seconds of 100 Hz mel frames
    bench_frames = max(20, int(round(bench_seconds * 100)))
    bench_mel = np.random.randn(1, bench_frames, config.n_mels).astype(np.float32)
    bench_len = np.array([bench_frames], dtype=np.int64)
    bench_inputs = {"mel": bench_mel, "mel_lengths": bench_len}

    # Warmup
    sess_int8.run(None, bench_inputs)
    t0 = time.perf_counter()
    for _ in range(bench_iters):
        sess_int8.run(None, bench_inputs)
    int8_ms = (time.perf_counter() - t0) * 1000.0 / float(bench_iters)

    sess_fp32.run(None, bench_inputs)
    t1 = time.perf_counter()
    for _ in range(bench_iters):
        sess_fp32.run(None, bench_inputs)
    fp32_ms = (time.perf_counter() - t1) * 1000.0 / float(bench_iters)

    report = {
        "fp32_path": str(fp32_path),
        "int8_path": str(int8_path),
        "fp32_mb": round(fp32_path.stat().st_size / (1024 * 1024), 3),
        "int8_mb": round(int8_path.stat().st_size / (1024 * 1024), 3),
        "fp32_cosine_sim": round(fp32_cos, 6),
        "int8_cosine_sim": round(int8_cos, 6),
        "fp32_max_abs_diff": round(fp32_max_diff, 6),
        "greedy_match_fp32": pt_text == fp32_text,
        "greedy_match_int8": pt_text == int8_text,
        "bench_audio_s": bench_seconds,
        "fp32_cpu_ms": round(fp32_ms, 2),
        "int8_cpu_ms": round(int8_ms, 2),
        "fp32_rtf": round((fp32_ms / 1000.0) / bench_seconds, 4),
        "int8_rtf": round((int8_ms / 1000.0) / bench_seconds, 4),
    }
    (out_root / "export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export SC-Loop-ASR to FP32 & INT8 ONNX")
    parser.add_argument("--ckpt", required=True, help="Trained checkpoint directory")
    parser.add_argument("--out", required=True, help="Output ONNX directory")
    parser.add_argument("--bench-seconds", type=float, default=5.0)
    parser.add_argument("--bench-iters", type=int, default=10)
    args = parser.parse_args(argv)
    export_and_benchmark(
        ckpt_dir=args.ckpt,
        out_dir=args.out,
        bench_seconds=args.bench_seconds,
        bench_iters=args.bench_iters,
    )


if __name__ == "__main__":
    main()
