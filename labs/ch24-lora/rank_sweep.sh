#!/bin/sh
# Lab 24b: rank sweep on SmolLM2-135M, all seven targets, alpha = 2r, plain and rsLoRA (alpha = r with 1/sqrt(r)).
# One run at a time; about the cost of Chapter 18's masked run each. Not to be started while memory is tight.
cd "$(dirname "$0")"
for r in 1 4 16 64; do
  python3 lab_lora.py r$r --rank $r --alpha $((2 * r)) > log-r$r.txt 2>&1
  python3 lab_lora.py rs$r --rank $r --alpha $r --rslora > log-rs$r.txt 2>&1
done
python3 lab_lora.py r8 --rank 8 --alpha 16 > log-r8.txt 2>&1
python3 lab_lora.py dora8 --variant dora --rank 8 --alpha 16 > log-dora8.txt 2>&1
python3 lab_lora.py pissa8 --variant pissa --rank 8 --alpha 16 --lr 5e-5 > log-pissa8.txt 2>&1
python3 lab_lora.py qv8 --targets qv --rank 8 --alpha 16 > log-qv8.txt 2>&1
echo DONE > sweep.done
