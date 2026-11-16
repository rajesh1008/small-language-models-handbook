# Chapter 22: prompt, retrieve or fine-tune

All scripts are local. None calls a cloud model or loads model weights.

- `python failure_audit.py`: re-analyses saved Chapter 12/18 outputs on the same 62 test reports. Labels are
  triage heuristics, not causal proof. `--raw` disables text normalisation as a deliberate diagnostic failure.
- `python retrieval_probe.py`: deterministic 4,000-note TF-IDF probe, seed 7 corpus / seed 11 questions.
  Requires scikit-learn (run used 1.9.1). It creates synthetic queries and programmatic relevance labels, not
  human labels or an end-to-end RAG evaluation. Depot/equipment/code filters use known query metadata; a
  production system must separately evaluate extracting those fields. Freshness checks exact note presence,
  not whether a model gives a correct answer. Peak process RSS in the observed run: about 191 MB.
- `python decision_table.py`: an illustrative first-lever rule, not a learned recommender. Extraction/routing
  measurements come from Chapter 12; email score and example counts are planning assumptions. Thresholds
  such as 300 examples are not measured universal constants.
- `python prompt_cost.py`: tokenizer only, from the local Chapter 18 checkpoint. Compares content and
  ChatML role tokens on one tokenizer. Mean totals omit the final user-role wrapper, generation prefix and
  JSON schema delivery used by some runtimes; they are not exact production API token bills.
- `python -m unittest discover -s . -p 'test_*.py'`: four deterministic rule tests.

Results JSON files preserve the actual outputs. This lab deliberately does not fit or run new language
models while the Part III training lanes share a 16 GB box.
