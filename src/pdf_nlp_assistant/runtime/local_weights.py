"""Checks for complete model and tokenizer assets already present on disk."""

from __future__ import annotations

import json
from pathlib import Path


def has_transformer_weights(model_dir: Path) -> bool:
    if not (model_dir / "config.json").is_file():
        return False
    for filename in ("model.safetensors", "pytorch_model.bin"):
        if (model_dir / filename).is_file():
            return True
    for filename in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index_path = model_dir / filename
        if not index_path.is_file():
            continue
        try:
            weight_map = json.loads(index_path.read_text(encoding="utf-8")).get(
                "weight_map", {}
            )
        except (OSError, ValueError):
            continue
        if weight_map and all(
            (model_dir / shard).is_file() for shard in set(weight_map.values())
        ):
            return True
    return False


def has_tokenizer_assets(model_dir: Path) -> bool:
    return any(
        (model_dir / filename).is_file()
        for filename in (
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
            "vocab.json",
            "sentencepiece.bpe.model",
            "spiece.model",
        )
    )


def cached_transformer_directory(repository: str) -> Path | None:
    """Return a Hugging Face snapshot already cached locally, without fetching it."""
    try:
        from huggingface_hub import try_to_load_from_cache

        config_path = try_to_load_from_cache(repository, "config.json")
    except (ImportError, OSError, ValueError):
        return None
    if not isinstance(config_path, str) or not Path(config_path).is_file():
        return None
    return Path(config_path).parent
