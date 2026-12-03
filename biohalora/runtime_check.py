"""Qwen3-4B runtime validation from the verified offline cache; no downloads, no training."""

import argparse
import importlib
import json
import sys
from pathlib import Path

from biohalora.infer import MODEL, REVISION
from biohalora.validate_config import read_config, validate_config


def _snapshot(cache_root):
    root = Path(cache_root) / "hub" / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION
    if not root.is_dir():
        raise ValueError(f"Verified snapshot missing for {MODEL}@{REVISION}")
    return root


def check(cache_root, config_path, halo_root="/workspace"):
    """Load the pinned Qwen3 checkpoint offline and assert config, tokenizer, forward and template agree."""
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    AutoConfig = transformers.AutoConfig
    AutoModelForCausalLM = transformers.AutoModelForCausalLM
    AutoTokenizer = transformers.AutoTokenizer

    snapshot = str(_snapshot(cache_root))
    config = validate_config(read_config(config_path), root=Path(halo_root), phase="2B")
    model_config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    if model_config.model_type != "qwen3":
        raise ValueError(f"Pinned checkpoint is not Qwen3 (model_type={model_config.model_type})")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
        tokenize=False, add_generation_prompt=False)
    template_head = "<|im_start|>assistant\n"
    if template_head not in rendered:
        raise ValueError("Qwen3 chat template does not emit the configured assistant header")
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
                                                 torch_dtype=torch.bfloat16).eval()
    if model.config.num_hidden_layers != model_config.num_hidden_layers:
        raise ValueError("Loaded model layer count differs from the pinned config")
    input_ids = torch.tensor([tokenizer.encode("Halo runtime check", add_special_tokens=False)], dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits
    if logits.shape[-1] != model_config.vocab_size or not torch.isfinite(logits).all():
        raise ValueError("Qwen3 forward produced non-finite logits or an unexpected vocabulary width")
    return {"mode": "qwen3_runtime", "model": MODEL, "revision": REVISION, "model_type": model_config.model_type,
            "layers": model_config.num_hidden_layers, "vocab_size": model_config.vocab_size,
            "assistant_template": template_head, "forward_checked": True, "config": config,
            "runtime_validated": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default="/outputs/hf")
    parser.add_argument("--halo-root", default="/workspace")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(check(args.cache_root, args.config, args.halo_root), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
