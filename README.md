# The Small Language Models Handbook — Companion Source-Code Repository

Official public companion repository for **The Small Language Models Handbook** by **Rajesh Ranjan Mahapatra** (`https://github.com/rajesh1008/small-language-models-handbook`).

Every chapter in the book links directly to its runnable laboratory scripts, reproducible verification tests, configuration manifests and benchmark summaries below.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Complete Chapterwise Companion Code Index (Chapters 1–30)

| Chapter | Topics | Companion Lab Directories |
|---:|---|---|
| **Chapter 1** | Choosing small models & the workbench (Topics 1–2) | [`labs/ch01-the-case-for-small`](labs/ch01-the-case-for-small), [`labs/ch02-the-workbench`](labs/ch02-the-workbench) |
| **Chapter 2** | Tokenisation, embeddings & attention (Topics 3–4) | [`labs/ch03-text-becomes-numbers`](labs/ch03-text-becomes-numbers), [`labs/ch04-attention-from-first-principles`](labs/ch04-attention-from-first-principles) |
| **Chapter 3** | Building Sparrow & modern SLMs (Topics 5–6) | [`labs/ch05-building-sparrow`](labs/ch05-building-sparrow), [`labs/ch06-inside-a-modern-small-model`](labs/ch06-inside-a-modern-small-model) |
| **Chapter 4** | Resource arithmetic for small models (Topic 7) | [`labs/ch07-the-arithmetic-of-small`](labs/ch07-the-arithmetic-of-small) |
| **Chapter 5** | Generation & programming local models (Topics 8–9) | [`labs/ch08-how-a-model-chooses-its-next-word`](labs/ch08-how-a-model-chooses-its-next-word), [`labs/ch09-programming-local-models`](labs/ch09-programming-local-models) |
| **Chapter 6** | Evaluation, fairness, calibration & M5 verification (Topics 10–11) | [`labs/ch10-measuring-language-models`](labs/ch10-measuring-language-models), [`labs/ch11-building-your-own-evaluation-set`](labs/ch11-building-your-own-evaluation-set), [`labs/ch06-eval-m5`](labs/ch06-eval-m5) |
| **Chapter 7** | Selecting the right small model (Topic 12) | [`labs/ch12-choosing-the-right-small-model`](labs/ch12-choosing-the-right-small-model) |
| **Chapter 8** | Pretraining data & tokeniser design (Topics 13–14) | [`labs/ch13-data-for-pretraining`](labs/ch13-data-for-pretraining), [`labs/ch14-training-a-tokenizer`](labs/ch14-training-a-tokenizer) |
| **Chapter 9** | Architecture, training loops & pretraining Sparrow (Topics 15–17) | [`labs/ch15-configuring-the-architecture`](labs/ch15-configuring-the-architecture), [`labs/ch16-the-training-loop`](labs/ch16-the-training-loop), [`labs/ch17-pretraining-sparrow`](labs/ch17-pretraining-sparrow) |
| **Chapter 10** | SFT, preference alignment & RL reasoners (Topics 18–20) | [`labs/ch18-supervised-fine-tuning`](labs/ch18-supervised-fine-tuning), [`labs/ch19-preference-alignment`](labs/ch19-preference-alignment), [`labs/ch20-rl-small-reasoners`](labs/ch20-rl-small-reasoners) |
| **Chapter 11** | Distillation & structural pruning (Topic 21) | [`labs/ch21-distillation-and-pruning`](labs/ch21-distillation-and-pruning) |
| **Chapter 12** | Prompt/retrieve/fine-tune, full FT & LoRA (Topics 22–24) | [`labs/ch22-prompt-retrieve-or-fine-tune`](labs/ch22-prompt-retrieve-or-fine-tune), [`labs/ch23-full-fine-tuning`](labs/ch23-full-fine-tuning), [`labs/ch24-lora`](labs/ch24-lora) |
| **Chapter 13** | Structured outputs, merging, unlearning & drift (Topics 25–26) | [`labs/ch25-structured-outputs`](labs/ch25-structured-outputs), [`labs/ch26-merging`](labs/ch26-merging), [`labs/ch13-unlearning`](labs/ch13-unlearning), [`labs/ch13-drift-evolution`](labs/ch13-drift-evolution) |
| **Chapter 14** | Domain specialisation: code, science & medicine (Topics 27–28) | [`labs/ch27-code-models`](labs/ch27-code-models), [`labs/ch28-science-medicine-languages`](labs/ch28-science-medicine-languages) |
| **Chapter 15** | Number formats & quantisation fundamentals (Topics 29–30) | [`labs/ch29-number-formats`](labs/ch29-number-formats), [`labs/ch30-quantization-from-first-principles`](labs/ch30-quantization-from-first-principles) |
| **Chapter 16** | Granularity, PTQ calibration & LLM quantisation (Topics 31–33) | [`labs/ch31-granularity`](labs/ch31-granularity), [`labs/ch32-ptq-and-calibration`](labs/ch32-ptq-and-calibration), [`labs/ch33-quantizing-llms`](labs/ch33-quantizing-llms) |
| **Chapter 17** | Compressing the KV cache (Topic 34) | [`labs/ch34-kv-cache`](labs/ch34-kv-cache) |
| **Chapter 18** | QAT, sparsity, pruning & offloading (Topics 35–36) | [`labs/ch35-qat-and-low-bit`](labs/ch35-qat-and-low-bit), [`labs/ch36-pruning-sparsity-and-offloading`](labs/ch36-pruning-sparsity-and-offloading), [`labs/ch06-eval-m5`](labs/ch06-eval-m5) |
| **Chapter 19** | Model formats, graph runtimes & GGUF/llama.cpp (Topics 37–38) | [`labs/ch37-model-formats-and-graph-runtimes`](labs/ch37-model-formats-and-graph-runtimes), [`labs/ch38-gguf-and-llamacpp`](labs/ch38-gguf-and-llamacpp) |
| **Chapter 20** | GPU engines, accelerators & Apple Silicon (Topics 39–40) | [`labs/ch39-gpu-engines-and-packaging`](labs/ch39-gpu-engines-and-packaging), [`labs/ch40-apple-silicon`](labs/ch40-apple-silicon) |
| **Chapter 21** | Phones, boards, browser WebGPU & signed OTA (Topic 41) | [`labs/ch41-phones-boards-and-the-edge`](labs/ch41-phones-boards-and-the-edge), [`labs/ch21-edge-voice`](labs/ch21-edge-voice) |
| **Chapter 22** | Inference kernels, roofline & serving from scratch (Topics 42–43) | [`labs/ch42-inference`](labs/ch42-inference), [`labs/ch43-serving-service`](labs/ch43-serving-service), [`labs/ch22-kernels`](labs/ch22-kernels) |
| **Chapter 23** | Serving engines & optimisation campaigns (Topics 44–46) | [`labs/ch44-engines`](labs/ch44-engines), [`labs/ch45-optimisation`](labs/ch45-optimisation), [`labs/ch46-campaign`](labs/ch46-campaign) |
| **Chapter 24** | Local applications & voice/multimodal SLMs (Topics 47–48) | [`labs/ch47-local-apps`](labs/ch47-local-apps), [`labs/ch48-speech`](labs/ch48-speech), [`labs/ch21-edge-voice`](labs/ch21-edge-voice) |
| **Chapter 25** | Context, memory & hybrid/rerank retrieval (Topics 49–50) | [`labs/ch49-memory`](labs/ch49-memory), [`labs/ch50-retrieval`](labs/ch50-retrieval), [`labs/ch06-eval-m5`](labs/ch06-eval-m5) |
| **Chapter 26** | GraphRAG & durable cost-aware SLM agents (Topics 51–52) | [`labs/ch51-graphrag`](labs/ch51-graphrag), [`labs/ch52-agents`](labs/ch52-agents), [`labs/ch26-agents`](labs/ch26-agents) |
| **Chapter 27** | Test-time compute, routing & cascades (Topics 53–54) | [`labs/ch53-ttc`](labs/ch53-ttc), [`labs/ch54-routing`](labs/ch54-routing), [`labs/ch06-eval-m5`](labs/ch06-eval-m5) |
| **Chapter 28** | Production evaluation, privacy, security & governance (Topics 55–56) | [`labs/ch55-eval`](labs/ch55-eval), [`labs/ch56-security`](labs/ch56-security), [`labs/ch28-privacy`](labs/ch28-privacy), [`labs/ch28-security`](labs/ch28-security) |
| **Chapter 29** | FinOps economics, KServe/Ray Serve, OTel & SLO ops (Topics 57–58) | [`labs/ch57-economics`](labs/ch57-economics), [`labs/ch57-finops`](labs/ch57-finops), [`labs/ch58-ops`](labs/ch58-ops), [`labs/ch29-ops`](labs/ch29-ops) |
| **Chapter 30** | Unified Sparrow & Fieldnote capstones (Topics 59–60) | [`labs/ch59-capstone`](labs/ch59-capstone), [`labs/ch30-capstones`](labs/ch30-capstones) |

## Licence & Usage

Source code and laboratory scripts in this public companion repository are provided for educational and engineering verification alongside *The Small Language Models Handbook*. Manuscript text remains © Rajesh Ranjan Mahapatra.
