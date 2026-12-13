import inspect
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def save_environment_versions(path: Path, model_id: str, model_revision: str = "") -> None:
    import tokenizers
    import transformers
    import sys

    lines = [
        f"python={sys.version}",
        f"torch={torch.__version__}",
        f"transformers={transformers.__version__}",
        f"tokenizers={tokenizers.__version__}",
        f"model={model_id}",
        f"model_revision={model_revision}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def check_official_tokenizer(model_id: str, model_revision: str) -> tuple[list[dict], dict]:
    print(f"load_tokenizer signature={inspect.signature(AutoTokenizer.from_pretrained)}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=model_revision)
    print(f"tokenizer revision: {model_revision}")

    strings = ["12345678", "12,345,678", "12.345.678", "1,23,45,678"]
    rows = []
    for text in strings:
        encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoding["input_ids"]
        offsets = encoding["offset_mapping"]
        decoded = [tokenizer.decode([token_id], clean_up_tokenization_spaces=False) for token_id in ids]
        for token_id, (start, end), token_text in zip(ids, offsets, decoded):
            substring = text[start:end]
            assert substring == token_text, (model_id, text, substring, token_text)
        rows.append({
            "string": text,
            "count": len(ids),
            "tokens": [tokenizer.convert_ids_to_tokens(token_id) for token_id in ids],
        })
    return rows, {"model": model_id, "prompt": None}


def load_primary_model(
    model_id: str,
    model_revision: str,
    dtype: torch.dtype = torch.float32,
    token: str | None = None,
):
    print(f"Loading tokenizer: {model_id} at {model_revision}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=model_revision,
        token=token,
    )
    print("Tokenizer loaded.", flush=True)
    print(f"Loading model weights with dtype={dtype}.", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=model_revision,
        dtype=dtype,
        token=token,
    )
    model.eval()
    print("Model loaded and set to eval mode.", flush=True)
    return tokenizer, model
