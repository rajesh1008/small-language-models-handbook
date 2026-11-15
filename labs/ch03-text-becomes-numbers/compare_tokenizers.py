"""Chapter 3: count tokens for the same work orders under two tokenizers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fieldnote.corpus import build_corpus  # noqa: E402
from sparrow.tokenizer.bpe import BPETokenizer  # noqa: E402

text = build_corpus(200, seed=11)
ours = BPETokenizer()
ours.train(build_corpus(300, seed=7), vocab_size=512)
rows = [("Sparrow BPE (512)", len(ours.encode(text)))]
try:
    from transformers import AutoTokenizer
    qwen = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    rows.append((f"Qwen3 ({len(qwen):,})", len(qwen.encode(text))))
    note = "Error E31 at 3°C; part 7731-B; café"
    print("Qwen3 pieces:", qwen.tokenize(note))
except Exception as e:  # offline machines: the comparison is optional
    print("Qwen3 tokenizer unavailable:", type(e).__name__)
print(f"{len(text):,} characters")
for name, n in rows:
    print(f"{name:20} {n:7,} tokens  {len(text) / n:5.2f} chars/token")
