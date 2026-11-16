"""Chapter 17: tokenize the pretraining mixture into flat uint16 token files.

Sources: FineWeb-Edu sample/10BT shard 000_00000 (downloaded 16 Nov 2026), Fieldnote work orders (synthetic, from
fieldnote.corpus) and the Chapter 13 Wikipedia HVAC/lift articles. Documents are separated by <|endoftext|>.
Row groups 0..N-1 are training, the last 4 row groups are validation; documents whose id appears in the
Chapter 13 held-out sample are dropped. Usage: python prepare_data.py --row-groups 120
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
import sys; sys.path.insert(0, str(ROOT))
from fieldnote.corpus import build_corpus  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--row-groups", type=int, default=120)
ap.add_argument("--notes", type=int, default=60000); a = ap.parse_args()
tok = Tokenizer.from_file(str(ROOT / "labs/ch14-training-a-tokenizer/tok-bpe-16384.json"))
EOT = tok.token_to_id("<|endoftext|>")
pf = pq.ParquetFile(HERE / "data/fineweb-edu-000_00000.parquet")
ch13 = {json.loads(l)["id"] for l in (ROOT / "labs/ch13-data-for-pretraining/data/fineweb_sample.jsonl").read_text().splitlines() if l.strip()}


def encode(texts):
    out = []
    for e in tok.encode_batch(texts):
        out.extend(e.ids); out.append(EOT)
    return out


def write(name, groups, extra=()):
    t0, n_docs, n_bytes, dropped = time.time(), 0, 0, 0
    with open(HERE / f"data/{name}.bin", "wb") as f:
        for i, g in enumerate(groups):
            t = pf.read_row_group(g, columns=["id", "text"])
            texts = [x for x, d in zip(t.column("text").to_pylist(), t.column("id").to_pylist()) if d not in ch13]
            dropped += t.num_rows - len(texts)
            n_docs += len(texts); n_bytes += sum(len(x.encode()) for x in texts)
            f.write(np.array(encode(texts), dtype=np.uint16).tobytes())
            if i % 20 == 0:
                print(f"  {name}: row group {i + 1}/{len(groups)}, {time.time() - t0:.0f}s", flush=True)
        for label, texts in extra:
            n_docs += len(texts); n_bytes += sum(len(x.encode()) for x in texts)
            f.write(np.array(encode(texts), dtype=np.uint16).tobytes())
    n_tok = os.path.getsize(HERE / f"data/{name}.bin") // 2
    return {"split": name, "docs": n_docs, "tokens": n_tok, "bytes": n_bytes, "bytes_per_token": round(n_bytes / n_tok, 3),
            "dropped_overlap_with_ch13": dropped, "seconds": round(time.time() - t0)}


notes_tr = [n for n in build_corpus(a.notes, seed=17).strip().split("\n") if n]
notes_va = [n for n in build_corpus(2000, seed=99).strip().split("\n") if n]
wiki = [json.loads(l)["text"] for l in (ROOT / "labs/ch13-data-for-pretraining/data/wikipedia.jsonl").read_text().splitlines() if l.strip()]
meta = {"tokenizer": "tok-bpe-16384.json", "eot": EOT, "source": "HuggingFaceFW/fineweb-edu sample/10BT 000_00000.parquet"}
meta["train"] = write("train", range(a.row_groups), extra=[("notes", notes_tr), ("wiki", wiki[:-24])])
meta["val_web"] = write("val_web", range(pf.num_row_groups - 4, pf.num_row_groups))
meta["val_notes"] = write("val_notes", [], extra=[("notes", notes_va)])
(HERE / "data/meta.json").write_text(json.dumps(meta, indent=1))
print(json.dumps(meta, indent=1))
