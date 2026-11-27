# Teaching a 0.5B LLM arithmetic with LoRA: format or skill?

Parameter-efficient supervised fine-tuning (SFT) of **Qwen2.5-0.5B (base)** with **LoRA**, trained to solve `(a + b) * c` problems and answer in a strict, machine-checkable format. The project goes beyond "accuracy went up" and asks a sharper question:

> **Does SFT teach a model arithmetic, or teach it how to express arithmetic it already knows?**

## Results

| | Test accuracy | Test format compliance | Val accuracy |
|---|---|---|---|
| Base model | 0.00 | 0.00 | 0.00 |
| **After LoRA SFT** | **0.99** | **1.00** | **1.00** |

| Cost | |
|---|---|
| Trainable parameters | **540,672 of 494.6M (0.11%)** |
| Training time | **45 s** (125 optimizer steps) |
| Peak GPU memory | **4.2 GB** on a single NVIDIA T4 |

![Training and validation loss](assets/loss_curve.png)

## Key finding: mostly format, partly skill

The base model scores 0% because it never writes a `Final:` line and never stops, not because it can't add. Three diagnostics separate format from skill:

| | Base, zero-shot | Base, 3-shot (29 answered) | After SFT |
|---|---|---|---|
| Correct answer present | 88 / 100 (lenient parse) | 27 / 29 | 99 / 100 |
| Sum-step errors | 5 | 0 | 0 |
| Multiply-step errors | 5 | 2 | 1 |

- **Expression (main effect):** the base model already produced the correct number in 88% of cases, and few-shot prompting alone got 27 of 29 attempted problems right.
- **Real learning (smaller effect):** arithmetic errors fell from 12 to 1. All addition errors disappeared because the trained format makes the model **write the intermediate sum** before multiplying, a simple form of step-by-step reasoning. Two multiplication errors that the base model made under every prompt were fixed.
- **Limits remain:** the single remaining error (`114 * 8 = 892`) is the exact mistake the base model made before training.

## What's inside

- **Leak-free data:** 1,000 / 100 / 100 problems sampled without replacement from all 78,408 triples, using an order-free key so `(a, b, c)` and `(b, a, c)` can never be split across train and test.
- **Completion-only loss masking:** prompt tokens are labeled `-100`, and EOS is appended manually and kept in the loss so the model learns to stop. Padding masks are built from lengths, because `pad == eos` in this tokenizer and masking by token ID would silently remove the real EOS.
- **LoRA (r = 8, alpha = 16) on `q_proj` and `v_proj`** in all 24 layers, with frozen fp32 base weights.
- **Custom training loop:** AdamW on adapter parameters only, FP16 autocast with gradient scaling, gradient accumulation, clipping, and periodic validation loss.
- **Strict evaluation harness:** greedy decoding, left-padded batched generation, and an exact "one `Final:` line" rule, backed by unit tests for the scoring edge cases.
- **Diagnostics:** lenient parsing, few-shot prompting with the adapter disabled, and a step-level error classifier (sum vs multiply vs format).
- **Sanity checks throughout:** split disjointness, masking correctness, EOS survival under padding, and length budget.

## Repository structure

```
lora_sft_arithmetic.ipynb   end-to-end notebook with outputs from the run
docs/THEORY_NOTES.md        the concepts behind every step (LoRA, masking, GQA, mixed precision, evaluation)
results/
  summary.json              headline metrics and hyperparameters
  full_results.json         all model outputs, loss logs, timing, memory
  diagnostics.json          lenient and few-shot analysis
  adapter/                  LoRA adapter config (and weights)
assets/loss_curve.png
requirements.txt
```

## Reproduce

Open `lora_sft_arithmetic.ipynb` in Google Colab with a **T4 GPU** runtime and run all cells. Evaluation (generating answers before and after training) takes longer than the training itself. The data split, shuffling and decoding are seeded and greedy, though GPU kernels are not bit-for-bit deterministic, so numbers can shift slightly between runs.

**Stack:** PyTorch, Hugging Face Transformers, PEFT, Qwen2.5-0.5B

## Caveats

100 test problems means each one is 1%, the error counts are small, and this is a single seed. The lenient metric is an upper bound on the base model's ability.
