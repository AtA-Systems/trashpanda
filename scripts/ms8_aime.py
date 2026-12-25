"""MS8: frozen contiguous Qwen3 block exchanges on AIME 2025."""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

DATA = "https://huggingface.co/datasets/MathArena/aime_2025/resolve/c94da77eb22bbd6439e62a323bec18493a421302/data/train-00000-of-00001.parquet"
SHA = "9f9066ff48ad2e31f9bf1b1ac6d5e80693195f987985f2859f89dd25ffa51c2d"
MODELS = {
    "I": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
    "T": ("Qwen/Qwen3-4B-Thinking-2507", "768f209d9ea81521153ed38c47d515654e938aea"),
}


def dataset(path):
    import pyarrow.parquet as pq

    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("dataset digest")
    rows = pq.read_table(path).to_pylist()
    assert [r["problem_idx"] for r in rows] == list(range(1, 31))
    return rows


def extract(text):
    boxes = re.findall(r"\\boxed\s*\{([^{}]*)\}", text)
    if boxes and re.fullmatch(r"\s*[0-9]{1,3}\s*", boxes[-1]):
        return int(boxes[-1])
    return None


def partition(name):
    if name == "model.embed_tokens.weight":
        return 0
    if name in ("model.norm.weight", "lm_head.weight"):
        return 2
    layer = int(re.match(r"model\.layers\.(\d+)\.", name)[1])
    if not 0 <= layer < 36:
        raise ValueError(name)
    return 0 if layer < 9 else 1 if layer < 27 else 2


def assemble(combo):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    base, rev = MODELS[combo[2]]
    tokenizer = AutoTokenizer.from_pretrained(base, revision=rev, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        base, revision=rev, dtype=torch.float16, device_map={"": 0}
    ).eval()
    assert model.config.num_hidden_layers == 36 and model.config.tie_word_embeddings
    # Keep the decoder projection intact even when the embedding donor changes.
    if combo[0] != combo[2]:
        model.model.embed_tokens.weight = torch.nn.Parameter(
            model.lm_head.weight.clone(), False
        )
        model.config.tie_word_embeddings = False
    params = dict(model.named_parameters())
    probe = tokenizer("A short test", return_tensors="pt").to("cuda")
    before = model(**probe).logits
    for donor in sorted(set(combo)):
        repo, sha = MODELS[donor]
        index = hf_hub_download(repo, "model.safetensors.index.json", revision=sha)
        files = json.loads(Path(index).read_text())["weight_map"]
        groups = {}
        for key in params:
            if combo[partition(key)] != donor:
                continue
            source = "model.embed_tokens.weight" if key == "lm_head.weight" else key
            groups.setdefault(files[source], []).append((key, source))
        for shard, names in groups.items():
            path = hf_hub_download(repo, shard, revision=sha)
            with safe_open(path, framework="pt") as f:
                for key, source in names:
                    params[key].copy_(f.get_tensor(source))
    after = model(**probe).logits
    assert torch.isfinite(after).all()
    if len(set(combo)) == 1:
        assert torch.equal(before, after)
    return model, tokenizer


def run(args):
    import torch
    import transformers

    rows = dataset(args.data)
    gpu = torch.cuda.get_device_properties(0)
    assert gpu.name in ("Tesla T4", "NVIDIA T4")
    torch.manual_seed(42)
    start = time.monotonic()

    def emit(**fields):
        print(json.dumps(fields), flush=True)

    emit(
        combo=args.combo,
        gpu=gpu.name,
        bytes=gpu.total_memory,
        torch=torch.__version__,
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
        seed=42,
    )
    with torch.no_grad():
        model, tok = assemble(args.combo)
        emit(parameters=model.num_parameters(), load_s=time.monotonic() - start)
        for i in range(0, len(rows), 6):
            batch = rows[i : i + 6]
            prompts = [
                tok.apply_chat_template(
                    [
                        dict(
                            role="user",
                            content=r["problem"]
                            + "\nPlease reason step by step, and put your final integer answer within \\boxed{}.",
                        )
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for r in batch
            ]
            x = tok(
                prompts, padding=True, add_special_tokens=False, return_tensors="pt"
            ).to("cuda")
            y = model.generate(
                **x,
                max_new_tokens=4096,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tok.pad_token_id,
            )[:, x.input_ids.shape[1] :]
            for row, ids in zip(batch, y.tolist()):
                text = tok.decode(ids, skip_special_tokens=True)
                emit(
                    id=row["problem_idx"],
                    prediction=extract(text),
                    tokens=sum(t != tok.pad_token_id for t in ids),
                    digest=hashlib.sha256(text.encode()).hexdigest(),
                    elapsed_s=time.monotonic() - start,
                )
        emit(
            peak_bytes=torch.cuda.max_memory_allocated(),
            total_s=time.monotonic() - start,
        )


def score(path, data):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 33 and "peak_bytes" in records[-1]
    predictions = records[2:-1]
    assert [p["id"] for p in predictions] == list(range(1, 31))
    correct = sum(
        p["prediction"] == r["answer"] for p, r in zip(predictions, dataset(data))
    )
    print(
        json.dumps(
            dict(
                correct=correct,
                n=30,
                accuracy=100 * correct / 30,
                invalid=sum(p["prediction"] is None for p in predictions),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--combo", choices=["III", "TTT", "ITI", "TIT", "IIT", "TII", "ITT", "TTI"]
    )
    modes.add_argument("--score", type=Path)
    args = parser.parse_args()
    if args.score:
        score(args.score, args.data)
    else:
        run(args)
