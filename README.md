# The Small Language Models Handbook: companion code

Code for *The Small Language Models Handbook* by Rajesh Ranjan Mahapatra. Two projects run through the book:

- **Sparrow** (`sparrow/`): a small GPT written from scratch in PyTorch, with a byte-level BPE tokenizer, RoPE, RMSNorm, SwiGLU, grouped-query attention, a top-k mixture-of-experts layer and a resource calculator.
- **Fieldnote** (`fieldnote/`): a private assistant for the fictional Harrow Field Services. It has a synthetic work-order corpus, a standard-library client for a local model server, and the scoreboard every chapter updates.

All data is synthetic. Harrow, its people and its customers are invented.

## Quick start

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -q
python labs/ch02-the-workbench/check_env.py
```

The tests run on any CPU in a few seconds. The labs that talk to a local model need Ollama (see Chapter 2). Labs that train run on a laptop CPU in minutes to about an hour.

## Layout

| Path | Contents |
|---|---|
| `sparrow/tokenizer/bpe.py` | Byte-level BPE, written for reading rather than speed (Chapter 3) |
| `sparrow/model/` | Attention, blocks, the Sparrow GPT, GQA/MLA helpers, MoE (Chapters 4 to 6) |
| `sparrow/calc/resources.py` | Parameters, bytes, KV cache, FLOPs, roofline and scaling-law arithmetic (Chapter 7) |
| `sparrow/data/text.py` | Train/validation split and batching |
| `fieldnote/` | Corpus generator, local model client, scoreboard |
| `labs/chNN-*/` | One folder of runnable scripts per chapter, each with a deliberate failure |
| `diagrams/` | Mermaid sources for every diagram in the book |
| `tests/` | CPU-only tests |

## Part I labs

| Chapter | Script | What it shows |
|---|---|---|
| 1 | `cost_latency_compare.py`, `cost_latency_v2.py` | Rent versus own, and the capacity and latency assumptions v1 hid |
| 2 | `check_env.py`, `first_chat.sh`, `measure_first_chat.py` | Workbench checks, first local chat, and a reasoning-model timeout that does not cancel the work |
| 3 | `lab_unicode_failure.py`, `bpe_by_hand.py`, `compare_tokenizers.py`, `boundary_demo.py`, `bigram.py --no-shift` | Closed vocabularies, BPE merges, token boundaries, and a too-good-to-be-true loss |
| 4 | `attention_by_hand.py`, `lab_remove_scaling.py` | Attention by hand, and softmax saturation without 1/sqrt(d) |
| 5 | `train_sparrow.py`, `lab_exploding_loss.py` | Training Sparrow, reading loss curves, and a learning rate that explodes without clipping |
| 6 | `compare_architectures.py` | MHA, GQA, MQA, MLA and MoE side by side |
| 7 | `kv_cache_size.py`, `roofline.py` | Memory and speed from first principles |

## Later chapters

Labs continue through Parts II to X in `labs/chNN-*/`. Each folder has the scripts for that chapter, and where a lab was measured for the book, the results JSON is checked in next to the script. You will need a local model server for some of them; the script and the chapter say which dest to load.

Model weight files (GGUF, safetensors, PyTorch `.pt` and similar) are not in this repository. Labs that need a weight tell you which public snapshot to download, and `.gitignore` keeps those files out of commits.

## Licence

MIT. See `LICENSE`.
