"""Chapter 8 thought experiment, measured: is temperature 0 deterministic?

Greedy-decodes the same prompts with Qwen3-0.6B (transformers, CPU) alone and inside a padded
batch, in fp32 and bf16, and with different thread counts, then compares logits and outputs.
"""
import torch

from common import chat_ids, load

PROMPTS = ["Summarise for the customer: the chiller at Dayton was not cooling; we replaced the "
           "expansion valve and it is working again.",
           "Explain in two sentences why a lift might stop between floors.",
           "Write a one-line job title for: boiler overheats after an hour, fault E24, Leeds.",
           "List three checks before restarting a rooftop unit that trips on start."]
N = 60


def greedy(model, tok, batch_prompts, target=0, threads=4):
    torch.set_num_threads(threads)
    tok.padding_side = "left"
    texts = [chat_ids(tok, p)[0] for p in batch_prompts]
    enc = tok(texts, return_tensors="pt", padding=True)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=N, do_sample=False, output_scores=True,
                             return_dict_in_generate=True, pad_token_id=tok.pad_token_id)
    seq = out.sequences[target, enc.input_ids.shape[1]:].tolist()
    first = out.scores[0][target].float()
    return seq, first


for dtype in (torch.float32, torch.bfloat16):
    tok, model = load(dtype=dtype)
    print(f"\n=== {str(dtype).split('.')[-1]} ===")
    for i, p in enumerate(PROMPTS):
        alone, l_alone = greedy(model, tok, [p])
        batched, l_batch = greedy(model, tok, [p] + [q for q in PROMPTS if q != p] + ["Hi."] * 4)
        threads1, l_t1 = greedy(model, tok, [p], threads=1)
        div = lambda a, b: next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), None)  # noqa: E731
        print(f"prompt {i}: max |dlogit| batch {float((l_alone - l_batch).abs().max()):.2e}, "
              f"threads {float((l_alone - l_t1).abs().max()):.2e} | first differing token: "
              f"batch {div(alone, batched)}, threads {div(alone, threads1)} (of {N})", flush=True)
        k = div(alone, batched)
        if k is not None:
            print(f"    alone:   ...{tok.decode(alone[max(0, k - 6):k + 8])!r}")
            print(f"    batched: ...{tok.decode(batched[max(0, k - 6):k + 8])!r}")
