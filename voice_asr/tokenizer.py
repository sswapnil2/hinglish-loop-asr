"""Compact CTC tokenizers for English, Hinglish, and Devanagari speech."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Sequence


def normalize_text(text: str) -> str:
    """Unicode-normalize and lowercase text while preserving Indic scripts and digits."""
    s = unicodedata.normalize("NFC", text.strip().lower())
    return " ".join(s.split())


def _ctc_greedy_decode_batch(tokenizer, logits_or_ids, lengths=None) -> list[str]:
    """Collapse repeats and remove blanks from ``[B, T, V]`` logits or ``[B, T]`` argmax IDs."""
    import torch

    if isinstance(logits_or_ids, torch.Tensor):
        arr = logits_or_ids.argmax(dim=-1) if logits_or_ids.dim() == 3 else logits_or_ids
        seq_list = arr.detach().cpu().tolist()
        len_list = lengths.detach().cpu().tolist() if lengths is not None else [len(s) for s in seq_list]
    else:
        import numpy as np

        np_arr = np.asarray(logits_or_ids)
        if np_arr.ndim == 3:
            np_arr = np_arr.argmax(axis=-1)
        seq_list = np_arr.tolist()
        len_list = list(lengths) if lengths is not None else [len(s) for s in seq_list]

    results: list[str] = []
    for seq, valid_len in zip(seq_list, len_list):
        collapsed: list[int] = []
        prev = -1
        for tok_id in seq[: int(valid_len)]:
            if tok_id != tokenizer.blank_id and tok_id != prev:
                collapsed.append(int(tok_id))
            prev = int(tok_id)
        results.append(tokenizer.decode(collapsed))
    return results


class CharCTCTokenizer:
    """Zero-dependency character CTC tokenizer for English, Hinglish, and Hindi.

    Token ID 0 is reserved for CTC ``<blank>`` and ID 1 for ``<unk>``.
    """

    kind = "char"
    blank_id = 0
    unk_id = 1

    def __init__(self, vocab: Sequence[str] | None = None) -> None:
        if vocab is None:
            chars: list[str] = ["<blank>", "<unk>", " "]
            chars.extend(list("abcdefghijklmnopqrstuvwxyz"))
            chars.extend(list("0123456789"))
            chars.extend(list(".,?!'-:/₹%"))
            # Devanagari Unicode block (U+0900..U+097F) for Hindi/Marathi/code-switched transcripts
            chars.extend(chr(cp) for cp in range(0x0900, 0x0980))
            self.vocab = chars
        else:
            self.vocab = list(vocab)
        self.token_to_id = {tok: idx for idx, tok in enumerate(self.vocab)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        norm = normalize_text(text)
        return [self.token_to_id.get(ch, self.unk_id) for ch in norm]

    def decode(self, ids: Sequence[int]) -> str:
        out: list[str] = []
        for idx in ids:
            if idx == self.blank_id or idx < 0 or idx >= len(self.vocab):
                continue
            tok = self.vocab[idx]
            if tok == "<unk>":
                continue
            out.append(tok)
        return " ".join("".join(out).split())

    def ctc_greedy_decode(
        self,
        logits_or_ids,
        lengths=None,
    ) -> list[str]:
        """Collapse repeats and remove blanks from ``[B, T, V]`` logits or ``[B, T]`` argmax IDs."""
        return _ctc_greedy_decode_batch(self, logits_or_ids, lengths)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"kind": self.kind, "vocab": self.vocab}
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "CharCTCTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(vocab=payload["vocab"])


class SentencePieceCTCTokenizer:
    """Optional SentencePiece subword tokenizer with CTC blank at ID 0."""

    kind = "sentencepiece"
    blank_id = 0

    def __init__(self, model_path: str | Path) -> None:
        try:
            import sentencepiece as spm  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError("SentencePieceCTCTokenizer requires 'sentencepiece'.") from exc
        self.model_path = str(model_path)
        self.sp = spm.SentencePieceProcessor(model_file=self.model_path)

    @property
    def vocab_size(self) -> int:
        # Reserve ID 0 for CTC blank; shift all SPM IDs by +1
        return int(self.sp.get_piece_size()) + 1

    def encode(self, text: str) -> list[int]:
        norm = normalize_text(text)
        return [int(i) + 1 for i in self.sp.encode(norm, out_type=int)]

    def decode(self, ids: Sequence[int]) -> str:
        sp_ids = [int(i) - 1 for i in ids if int(i) > 0]
        return " ".join(self.sp.decode(sp_ids).split())

    def ctc_greedy_decode(self, logits_or_ids, lengths=None) -> list[str]:
        return _ctc_greedy_decode_batch(self, logits_or_ids, lengths)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"kind": self.kind, "model_path": Path(self.model_path).name}
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p

    @classmethod
    def train_spm(
        cls,
        texts: Sequence[str],
        model_prefix: str | Path,
        vocab_size: int = 1024,
    ) -> "SentencePieceCTCTokenizer":
        try:
            import sentencepiece as spm  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError("Training SentencePiece requires 'sentencepiece'.") from exc
        prefix = Path(model_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        corpus_path = prefix.with_suffix(".corpus.txt")
        corpus_path.write_text("\n".join(normalize_text(t) for t in texts if t.strip()), encoding="utf-8")
        spm.SentencePieceTrainer.train(
            input=str(corpus_path),
            model_prefix=str(prefix),
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=0.9995,
            pad_id=-1,
            bos_id=-1,
            eos_id=-1,
            unk_id=0,
        )
        return cls(prefix.with_suffix(".model"))


def load_tokenizer(path: str | Path) -> CharCTCTokenizer | SentencePieceCTCTokenizer:
    """Load either CharCTCTokenizer or SentencePieceCTCTokenizer from its JSON metadata."""
    p = Path(path)
    payload = json.loads(p.read_text(encoding="utf-8"))
    kind = payload.get("kind", "char")
    if kind == "char":
        return CharCTCTokenizer(vocab=payload["vocab"])
    if kind == "sentencepiece":
        spm_file = p.parent / payload["model_path"]
        return SentencePieceCTCTokenizer(spm_file)
    raise ValueError(f"Unknown tokenizer kind: {kind}")
