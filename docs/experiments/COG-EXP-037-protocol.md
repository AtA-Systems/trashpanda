# Direct-token generation with the 30B coder

Owner: [COG-EXP-037](../research/record/COG-EXP-037.md)

## Distinct input contract

The [template study](COG-EXP-036-protocol.md) stopped before generation. Test only the exact literal ChatML string below through the raw completion interface, not the server chat template. No `/apply-template` or native chat parity claim. Before registration we separately observed that the reference user token is 872, not the old runner’s 882; the prior attempt stopped before that check. Reproduce `DIRECT_IDS` in `scripts/ms8_gguf.py` from the public reference with `tokenizers==0.22.2`:

```python
from hashlib import sha256
from urllib.request import urlopen
from tokenizers import Tokenizer
from scripts.ms8_gguf import DIRECT_IDS, SMOKE
url = 'https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/resolve/b2cff646eb4bb1d68355c01b18ae02e7cf42d120/tokenizer.json'
raw = urlopen(url, timeout=30).read()
assert sha256(raw).hexdigest() == '19564a48c4f71a2a1b937cce34c737a1e662b171c5f5d7edf641a15cd896f07d'
text = f'<|im_start|>user\n{SMOKE}<|im_end|>\n<|im_start|>assistant\n'
assert Tokenizer.from_str(raw.decode()).encode(text, add_special_tokens=False).ids == list(DIRECT_IDS)
```

Require the GGUF tokenizer to match every one of these 21 IDs and the separate end-of-text check before sending those IDs. Only the single fixed request is eligible. No model outputs were available for input selection.

## Fixed constraints

Run `python -I scripts/ms8_gguf_driver.py --direct-smoke --run runs/direct-private` after the [regional delivery checks](COG-EXP-036-protocol.md). Retain the [driver](COG-EXP-035-protocol.md), [original hardware, artifact, runtime, seed 42, 16-token cap, placement, generation and reporting criteria](COG-EXP-034-protocol.md). One T4. This is a separate direct-input protocol, not a retry of the incompatible chat template. Use only the remaining original window ending 26 December 2026 02:58:48 UTC, including release. Last allocation in this window, no retries. Report a returned response separately from validation and scheduler evidence. No physical residency or coding claim.
