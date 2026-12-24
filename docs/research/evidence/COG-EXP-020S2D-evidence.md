# S2D · Pretrained reader verification

Owner: [COG-EXP-020S2D](../record/COG-EXP-020S2D.md) · [Protocol](../../experiments/COG-EXP-020S2D-protocol.md) · [Report](../../../reports/cognition/COG-EXP-020S2D-report.md)

Pre-score commit `e9feacf`. The [input manifest](../../../reports/cognition/COG-EXP-020S2D-inputs.json) records model IDs, immutable revisions and SHA-256 for all files. Retrieve only listed files from the corresponding public Hugging Face revisions into a clean private directory per key, subject to applicable terms. No weights in the repository. The [score receipt](../../../reports/cognition/COG-EXP-020S2D.json) is the three output objects keyed by model.

From the repository root, use Python 3.12.3, PyTorch 2.15.0+cpu, Transformers 5.27.0, tokenizers 0.23.3, safetensors 0.8.0, NumPy 2.3.5, SciPy 1.16.3, scikit-learn 1.7.2. With the input directory and a new output directory:

```sh
export PYTHONPATH=src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for model in mini bne mde; do
  python -m scripts.probe_ms6_pretrained "$model" "$INPUT" "$OUT/$model.json" || exit 1
done
python -m pytest -q -m unit tests/test_probe_ms6_pretrained.py
```

Compare predictions and counts by route, not runtime. Each prediction in generator order is a non-null span and its start-plus-end margin over null. Nonpositive means abstain. Recompute exact matches, complete groups, class totals and the [screen decision](../record/COG-J-087.md). Native counts were independently reconstructed from 440 distinct generated rows per route, checking finite margins and substring membership. The probe panel hash matches S2; readout summaries include original/flip pairs, variants and shuffled labels. Native and passage scores were not used to tune prompts or thresholds.

Two x86-64 CPU threads, batch 16, evaluation mode, deterministic algorithms, eager attention. SafeTensors only, no remote code. No missing model weights. Transformers ignored MiniLM's unused pooler weight and bias; reported counts reflect loaded models rather than raw file tensors. No interruption or recovery during scoring. The first post-run comparison referenced the wrong historical panel field; verification used the original `panel_sha256` without rerunning models.
