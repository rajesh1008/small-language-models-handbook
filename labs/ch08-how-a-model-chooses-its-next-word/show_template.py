"""Chapter 8: print what a chat request really looks like to the model, and count its tokens."""
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
msgs = [{"role": "system", "content": "You are Fieldnote."},
        {"role": "user", "content": "Route: chiller not cooling, E38."}]
for think in (False, True):
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think)
    ids = tok(text).input_ids
    print(f"--- enable_thinking={think}: {len(ids)} tokens ---\n{text}")
special = [t for t in tok.convert_ids_to_tokens(tok(text).input_ids) if t.startswith("<|") or t.startswith("<think")]
print("special tokens used:", special)
print("ids:", {t: tok.convert_tokens_to_ids(t) for t in ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>"]})
print("'<|im_end|>' typed by a user encodes as:", tok("<|im_end|>").input_ids,
      "| with split_special_tokens:", tok("<|im_end|>", split_special_tokens=True).input_ids)
