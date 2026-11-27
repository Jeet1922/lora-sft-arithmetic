# Theory Notes: Parameter-Efficient Fine-Tuning of a Small LLM

A reference for every concept used in this project, written so it can be read on its own. Each section explains the idea, shows it with concrete numbers from Qwen2.5-0.5B where possible, and ends with the practical pitfalls.

## Contents

1. [The big picture](#1-the-big-picture)
2. [Causal language modeling and the loss](#2-causal-language-modeling-and-the-loss)
3. [Base models vs supervised fine-tuning](#3-base-models-vs-supervised-fine-tuning)
4. [Loss masking](#4-loss-masking)
5. [Tokenizer details that matter](#5-tokenizer-details-that-matter)
6. [Inside the attention block: projections and GQA](#6-inside-the-attention-block-projections-and-gqa)
7. [LoRA: low-rank adaptation](#7-lora-low-rank-adaptation)
8. [LoRA in code with PEFT](#8-lora-in-code-with-peft)
9. [Dataset design and leakage](#9-dataset-design-and-leakage)
10. [The training loop](#10-the-training-loop)
11. [GPU memory and mixed precision](#11-gpu-memory-and-mixed-precision)
12. [Generation](#12-generation)
13. [Evaluation](#13-evaluation)
14. [Experimental reasoning: format vs skill](#14-experimental-reasoning-format-vs-skill)
15. [Lessons from this run](#15-lessons-from-this-run)
16. [Pitfall checklist](#16-pitfall-checklist)
17. [Further reading](#17-further-reading)

---

## 1. The big picture

The pipeline in one view:

```
pretrained base model (frozen)
   + small trainable LoRA adapters
   + 1,000 worked examples, loss on the answer only
   = a model that solves the task in an exact format
```

Three ideas carry most of the weight:

- **SFT** turns a text-continuation model into one that answers in a chosen format.
- **Loss masking** makes the model learn the answer, not the question.
- **LoRA** makes fine-tuning cheap by training a tiny correction instead of the whole model.

---

## 2. Causal language modeling and the loss

A decoder-only language model reads tokens left to right and, at every position, outputs a score (logit) for every token in the vocabulary. Softmax turns those scores into a probability distribution over the next token.

Training uses **next-token cross-entropy**. At each position *t*, the loss is the negative log-probability the model assigned to the token that actually comes next:

$$\mathcal{L} = -\frac{1}{|S|}\sum_{t \in S} \log p_\theta(x_{t+1} \mid x_{\le t})$$

where *S* is the set of positions that count toward the loss. Pretraining uses every position. SFT uses only some of them (section 4).

**The shift.** The logits at position *t* predict the token at position *t+1*. Hugging Face models do this shift internally when you pass `labels`, so labels are passed **aligned** with `input_ids`. If you write the loss yourself, shift exactly once. Shifting twice trains the model to predict two tokens ahead.

**Optimizer.** Fine-tuning uses AdamW (section 10).

---

## 3. Base models vs supervised fine-tuning

| | Base model | SFT model |
|---|---|---|
| Trained on | huge amounts of raw text | (prompt, answer) pairs |
| Objective | next token everywhere | next token on the **answer** only |
| Behavior | continues text in whatever style seems likely | answers in the trained format and stops |

A base model asked `Question: (17 + 24) * 3 = ?` may well compute 123, but it writes it in some style it saw during pretraining ("The answer is (C) 123"), then keeps going with an unrelated new question. SFT doesn't need to teach it everything. Often it mainly teaches **format, procedure and when to stop**. Measuring how much of the gain is format and how much is new skill is the subject of section 14.

**Instruct vs base.** Instruct models are already fine-tuned for chat and expect a chat template (special tokens around each turn). With a base model the prompt is plain text, so no chat template is used.

---

## 4. Loss masking

In SFT, the whole sequence (prompt + completion) goes through the model, but only the completion is **graded**.

$$\mathcal{L}_{\text{SFT}} = -\sum_{t \in \text{answer tokens}} \log p_\theta(x_t \mid x_{<t})$$

### Why mask the prompt

1. **The goal is p(answer | prompt).** The prompt is always given at inference, so learning to generate prompts wastes capacity.
2. **Prompts can contain unpredictable content.** Here, *a*, *b* and *c* are uniformly random. No model can predict them, so an unmasked prompt adds a large loss floor and noisy gradients unrelated to the task. In the completion, by contrast, `17 + 24` is a copy (easy) and `41` is the actual computation (the signal you want).

### Mechanics

```python
prompt_ids = tok(prompt)["input_ids"]
comp_ids   = tok(completion)["input_ids"] + [tok.eos_token_id]
input_ids  = prompt_ids + comp_ids
labels     = [-100] * len(prompt_ids) + comp_ids
```

PyTorch's cross-entropy ignores positions labeled `-100` (its default `ignore_index`). They contribute zero loss and zero gradient. The remaining loss is averaged over the graded tokens.

**The boundary.** The last prompt position is masked, but its **logits** predict the first completion token, and that prediction counts. So the model learns p(first answer token | full prompt).

### EOS must be graded

If EOS is never in the loss, the model never learns to stop. After a correct `Final: 123` it keeps generating, often a new question with a second `Final:` line, which fails a strict "exactly one Final line" evaluation. Teaching the model to stop is part of teaching the format.

### The pad = EOS trap

Batches are padded to equal length. Pad positions need label `-100` and attention mask `0`. Many tokenizers, including Qwen's, use **the same token for pad and EOS**. Then this common line is a silent bug:

```python
labels[input_ids == tok.pad_token_id] = -100   # also masks the real EOS
```

**Fix:** build all masks from **sequence lengths and positions**, never by matching token IDs.

---

## 5. Tokenizer details that matter

**Digits are split one per token.** Qwen's tokenizer turns `123` into `1`, `2`, `3`. Every number is built from the same ten pieces, which makes arithmetic far more regular than with tokenizers that chunk numbers inconsistently (where `123` might be one token and `1234` might be `12` + `34`).

**Consequence for errors.** The model writes digits left to right, but carries in addition and multiplication flow right to left. To write the leading digit correctly, it must "know" the carries from the lower digits in advance. This is why multiplication with carries is where errors concentrate.

**EOS is not added automatically.** `tok(text)` returns no EOS for this model, so it must be appended by hand.

**Tokenize prompt and completion separately.** At inference the model receives exactly the prompt's token IDs. Tokenizing the joined string can merge tokens differently at the boundary, so training would see a slightly different prompt than evaluation.

**Keep the format identical everywhere.** One function builds every prompt for training and evaluation. Avoid ending a prompt with a trailing space, because byte-level BPE usually attaches spaces to the following token, so a lone trailing space is an unusual sequence.

**Padding side.**

| Use | Side | Why |
|---|---|---|
| Training | right | pads are masked anyway |
| Batched generation | **left** | a decoder continues from the last position, so the prompt must end at the right edge |

```
Right (wrong):  Question ... Answer: [PAD][PAD]   -> continues after PAD
Left (right):   [PAD][PAD] Question ... Answer:   -> continues after "Answer:"
```

---

## 6. Inside the attention block: projections and GQA

Attention turns each token vector into a **query** ("what am I looking for?"), a **key** ("what do I contain?") and a **value** ("what do I pass on?"), then mixes values across tokens:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right)V$$

In code, these are plain linear layers:

| Module | Role |
|---|---|
| `q_proj` | token vector to queries |
| `k_proj` | token vector to keys |
| `v_proj` | token vector to values |
| `o_proj` | combines heads back into one vector |

One transformer layer in Qwen2.5:

```
x -> [q_proj, k_proj, v_proj] -> attention -> o_proj -> + residual
  -> [gate_proj, up_proj] -> down_proj               -> + residual
```

Qwen2.5-0.5B has **24 layers** and a hidden size of **896**.

### Grouped-query attention (GQA)

Standard multi-head attention gives every head its own Q, K and V. Qwen2.5-0.5B has **14 query heads but only 2 key/value heads**, so groups of 7 query heads share one K and one V. K and V are what the KV cache stores during generation, so fewer K/V heads means a much smaller cache and faster decoding.

GQA changes the matrix shapes (head size 64):

| Layer | Shape (in to out) | Weights |
|---|---|---|
| `q_proj` | 896 to 896 (14 x 64) | 802,816 |
| `k_proj` | 896 to 128 (2 x 64) | 114,688 |
| `v_proj` | 896 to 128 (2 x 64) | 114,688 |

---

## 7. LoRA: low-rank adaptation

### The problem

Full fine-tuning updates every weight. A single 896 x 896 `q_proj` has 802,816 weights, and AdamW stores two more numbers for each trainable weight. Across a whole model, that's expensive.

### The idea

Freeze the pretrained weight **W** and learn a small additive correction:

$$h = Wx + \frac{\alpha}{r}\, BAx$$

For a layer with **n** inputs and **m** outputs (W is m x n):

- **A** is r x n. It compresses the input to r numbers.
- **B** is m x r. It expands those back to m numbers.
- **r** is the rank, chosen by you (8 or 16 is typical), with r much smaller than m and n.

```
x (896 numbers) -> A -> 8 numbers -> B -> 896 numbers
```

Everything flows through an r-dimensional bottleneck, so the correction BA has rank at most r.

### Why r(m + n) parameters instead of mn

A has rn entries and B has mr, so LoRA trains **r(m + n)** numbers. BA is still a full m x n matrix, but it is *built* from those numbers and never trained directly.

**Intuition: a multiplication table.** A 4 x 4 times table has 16 entries, but it is fully determined by one row and one column (8 numbers). That is exactly BA with r = 1. With r = 8, the correction is a sum of 8 such tables.

| Matrix | Full update (mn) | LoRA, r = 8 |
|---|---|---|
| `q_proj` 896 x 896 | 802,816 | 8 x (896 + 896) = 14,336 |
| `v_proj` 128 x 896 | 114,688 | 8 x (896 + 128) = 8,192 |
| Per layer | 917,504 | 22,528 |
| All 24 layers | 22.0M | **540,672** |

540,672 out of 494.6M total parameters is about **0.11%**. Note that mn counts the weights of **one** matrix, not of the network. The total is the sum over every matrix.

### Why low rank is enough

Fine-tuning does not teach a model a new language. It nudges existing capabilities (format, procedure, style). Empirically, the weight change needed for such adaptation has a low "intrinsic rank", so a rank-8 correction captures most of what a full update would.

### Initialization: B = 0, A random

- With B = 0, BA = 0, so the adapted model starts **exactly** at the pretrained model.
- Both can't be zero. B's gradient depends on Ax and A's gradient depends on B, so if both were zero, both gradients would stay zero forever. With A random, B moves on the first step, and then A starts learning.

### The alpha / r scale

`lora_alpha` sets the strength of the correction (here 16 / 8 = 2). Dividing by r keeps the update's magnitude roughly stable when you change r, so you don't have to retune the learning rate.

### Which layers to adapt

Here, `q_proj` and `v_proj` in every layer. Adapting queries changes *what each token attends to*, and adapting values changes *what information is passed along*. The original LoRA paper found Q + V to be a strong choice under a small parameter budget. Adapting all linear layers (including the MLP) is common when more capacity is needed.

### Merging

After training, the correction can be folded into the weight, `W' = W + (alpha / r) BA`, which gives a normal linear layer with **zero inference overhead**.

---

## 8. LoRA in code with PEFT

```python
config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                    lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
model = get_peft_model(model, config)
```

`get_peft_model`:
1. Sets `requires_grad = False` on every original weight.
2. Wraps each target layer, keeping the frozen `base_layer` and adding `lora_A` and `lora_B`.
3. Initializes B to zero.

**Useful facts:**
- **Count parameters yourself:** `sum(p.numel() for p in model.parameters() if p.requires_grad)`.
- **Optimize only trainable parameters:** pass the filtered list to AdamW.
- **Evaluate the base model without unloading anything:** `with model.disable_adapter():` temporarily turns LoRA off. Right after wrapping, before training, the model already equals the base model, because B = 0.
- **Saving:** `save_pretrained` writes only A and B, a few MB instead of a full model.
- **Precision:** load the base weights in fp32 and let autocast use FP16 for compute. Loading everything in FP16 and then using a gradient scaler can fail with "Attempting to unscale FP16 gradients".

---

## 9. Dataset design and leakage

**The space:** a, b in 1..99 and c in 2..9 gives 99 x 99 x 8 = 78,408 problems.

**The leak:** `(17 + 24) * 3` and `(24 + 17) * 3` are essentially the same problem. If one is in train and the other in test, the test measures memorization, not arithmetic.

**The fix:** an order-free key, `(min(a, b), max(a, b), c)`. Shuffle all triples with a fixed seed, walk the list, and keep a triple only if its key is unused. Split the first 1,200 into 1,000 / 100 / 100. This gives uniform sampling without replacement and no swap leaks in one pass.

| Split | Purpose | Rule |
|---|---|---|
| Train | learning | the only data the model trains on |
| Validation | monitoring loss during training | never trained on |
| Test | final reported numbers | touched only for the before and after evaluations |

**Good practice:**
- A **single function** builds prompts and completions everywhere.
- **Assert** split sizes, value ranges and key disjointness.
- **Fix showcase examples by rule** (for example the first 5 test problems) before looking at any outputs, so they can't be cherry-picked.

---

## 10. The training loop

The loop is standard: forward pass (loss on completion tokens), backward pass (only adapters get gradients), optimizer step, zero gradients.

**AdamW.** Adam gives each parameter an adaptive step size plus momentum. The "W" is *decoupled* weight decay, which pulls weights toward zero separately from the gradient step. LoRA typically uses learning rates around 1e-4 to 2e-4, higher than full fine-tuning (around 1e-5), because a small zero-initialized adapter is learning from scratch.

**Epochs vs steps.** An epoch is one pass over the training set. A step is one optimizer update. Loss curves should be plotted against **optimizer steps**. With 1,000 examples and an effective batch of 16, that's about 63 steps per epoch.

**Gradient accumulation.** Run several micro-batches, let their gradients add up, then take one step. This is mathematically equivalent to a bigger batch but uses less memory. Divide each micro-batch loss by the number of accumulation steps, otherwise the summed gradient is too large and acts like a higher learning rate.

**Gradient clipping** (for example to norm 1.0) is cheap insurance against a rare spike.

**Validation loss** uses the same masking, under `model.eval()` and `torch.no_grad()`, every N steps.

**Hand-written loop vs Hugging Face Trainer.** The Trainer saves code, but a custom loop makes every number explainable. The collator and masking must be written either way.

---

## 11. GPU memory and mixed precision

### What fills GPU memory during training

| Item | Full fine-tuning (fp32, 494M params) | LoRA (0.54M trainable) |
|---|---|---|
| Weights | ~2 GB | ~2 GB (frozen but loaded) |
| Gradients | ~2 GB | ~2 MB |
| AdamW state (2 per parameter) | ~4 GB | ~4 MB |
| Activations | depends on batch and length | **same as full fine-tuning** |

LoRA removes almost all gradient and optimizer memory, but **not activation memory**. To reach the adapters in layer 1, backpropagation must pass through all 24 layers, so their activations are still stored.

**The logits are surprisingly large.** Each position scores the full ~152K vocabulary: batch 8 x 64 tokens x 151,936 x 4 bytes is about 311 MB for one tensor. Large-vocabulary models are often limited by this.

### Mixed precision

- **FP32** uses 4 bytes per number. **FP16** uses 2, halving activation memory, and runs much faster on tensor cores.
- **Autocast** keeps master weights in FP32 but runs the heavy math in FP16.
- **The FP16 problem: underflow.** Its range is small, so tiny gradients round to zero and learning stalls.
- **The fix: gradient scaling.** Multiply the loss by a large factor before backward, unscale the gradients before the optimizer step, and skip the step if anything overflowed.
- **BF16** has FP32's range and needs no scaler, but older GPUs like the T4 don't support it.

```python
scaler = torch.amp.GradScaler("cuda")
with torch.autocast("cuda", dtype=torch.float16):
    loss = model(**batch).loss / accum
scaler.scale(loss).backward()
# every `accum` micro-batches:
scaler.unscale_(opt)
torch.nn.utils.clip_grad_norm_(params, 1.0)
scaler.step(opt)
scaler.update()
opt.zero_grad()
```

### Measuring cost correctly

- **Peak memory:** `torch.cuda.reset_peak_memory_stats()` before, `torch.cuda.max_memory_allocated()` after. `nvidia-smi` shows memory *reserved* by PyTorch's caching allocator, which is higher.
- **Time:** call `torch.cuda.synchronize()` before reading the clock. GPU work is asynchronous, and without it the timer can stop before the GPU finishes.

---

## 12. Generation

**Autoregressive loop:** feed the prompt, take the logits at the last position, choose a token, append it, repeat until EOS or a token limit.

**Greedy decoding** always picks the highest-scoring token. It is deterministic, which makes before/after comparisons fair. Sampling (temperature, top-p) is better for creative text but adds noise to accuracy measurements.

**Stopping.** `max_new_tokens` counts only generated tokens. A model that never learned EOS uses the full budget every time.

**KV cache.** Keys and values of earlier tokens are stored and reused, so each new step only processes the new token. GQA shrinks this cache.

**Batched generation checklist:**
- left padding with an attention mask
- explicit `pad_token_id` and `eos_token_id`
- slice off the prompt (`out[:, input_len:]`) before decoding
- `model.eval()` and `torch.no_grad()`
- restore right padding afterwards (a `try/finally` block is safest)
- identical settings for every evaluation that will be compared

---

## 13. Evaluation

Two metrics, defined strictly:

| Metric | Counts when |
|---|---|
| **Format compliance** | the output has **exactly one** line matching `Final: <integer>` |
| **Accuracy** | compliant **and** the integer is correct |

So accuracy can never exceed compliance, and the gap between them is "right format, wrong math".

```python
FINAL = re.compile(r"^Final:\s*(\d+)\s*$", re.M)
def score(text, truth):
    m = FINAL.findall(text)
    compliant = len(m) == 1
    return compliant, compliant and int(m[0]) == truth
```

Anchoring with `^...$` in multiline mode requires a whole line, and `findall` makes "exactly one" enforceable. Unit-test the edge cases: two Final lines, `Final answer:`, `Final: 123.0`, empty output, truncated output.

**Showcase examples** are chosen by a fixed rule before any outputs are seen, and printed with `repr()` so newlines are visible.

---

## 14. Experimental reasoning: format vs skill

### Low loss is not high accuracy

The loss averages over all completion tokens, most of which are easy (copied operands, newlines, "Final:"). One wrong digit barely moves the average but makes the whole answer wrong. Loss curves show *learning dynamics*, and accuracy shows *task success*, so you need both.

**Reading curves.** A fast drop followed by a flat tail is typical: the easy structure is learned first, the hard digits last. Train and validation close together means generalization. Validation rising while training falls means overfitting.

### Separating "teach" from "express"

A 0% baseline can hide real ability, because a strict metric fails a model on format alone. These diagnostics pull the two apart:

| Diagnostic | Question it answers |
|---|---|
| **Lenient parse** of base outputs | Does the right number appear anywhere? (an upper bound on existing ability) |
| **Few-shot prompting** of the base model | Can examples in the prompt alone unlock the format, with no training? |
| **Step-level error classification** | Is the failing step the sum, the product, or the format? |
| **Tracking individual problems** | Does a specific error persist from base to fine-tuned, or get fixed? |

Interpretation guide:
- High lenient accuracy and few-shot close to SFT means mostly **expression**.
- Errors fixed by SFT that persist across base prompts means real **learning**.
- The same error before and after means SFT **didn't change that skill**.

**A subtle point: the format is itself a procedure.** Writing the intermediate sum before multiplying is a simple form of chain-of-thought. SFT can improve results by teaching a better *way to use* existing arithmetic, which is neither pure format nor new knowledge.

### Statistical humility

With 100 test problems, each one is 1%. At 90% accuracy the standard error is about sqrt(0.9 x 0.1 / 100), roughly 3 percentage points, so small differences aren't meaningful. Report the seed count, and treat small error counts as suggestive.

---

## 15. Lessons from this run

| Observation | Lesson |
|---|---|
| Base model: 0% strict, 88% lenient | Strict metrics can hide large existing ability. Always check what the failures look like. |
| Few-shot: 27% strict, but 27 / 29 when it answered | A low score can come from a prompt artifact (empty outputs) rather than the skill being measured. |
| All 5 base addition errors vanished after SFT | Making the model write intermediate steps improves reliability. |
| The one remaining error (`114 * 8 = 892`) was the base model's exact mistake | SFT on 1,000 examples refines behavior but doesn't fully overwrite pretrained arithmetic. |
| Loss below 0.01 by step 34, second epoch flat | Format learning on a narrow task is fast. One epoch would have been enough. |
| 0.11% trainable, 45 s, 4.2 GB | LoRA makes this kind of experiment cheap enough to iterate on a free GPU. |

---

## 16. Pitfall checklist

- [ ] Prompt tokens labeled `-100`, completion and EOS graded
- [ ] EOS appended manually (the tokenizer doesn't add it)
- [ ] Padding masks built from lengths, not token IDs (pad == eos)
- [ ] Labels aligned with inputs when using HF's built-in loss (no double shift)
- [ ] Prompt and completion tokenized separately, one format function everywhere
- [ ] No leakage between splits (order-free keys)
- [ ] Base weights in fp32, autocast for FP16, gradient scaler on
- [ ] Optimizer receives only trainable parameters
- [ ] Loss divided by accumulation steps
- [ ] Left padding for batched generation, right padding for training
- [ ] Greedy decoding and identical settings for every compared evaluation
- [ ] Whole-line regex and "exactly one" rule, with unit tests
- [ ] Showcase examples fixed before inspecting outputs
- [ ] Synchronized timing and `max_memory_allocated` for cost
- [ ] Results saved to disk (notebook runtimes reset)

---

## 17. Further reading

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021 (arXiv:2106.09685)
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, 2023 (arXiv:2305.14314), the natural next step for larger models on small GPUs
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, 2023 (arXiv:2305.13245)
- Qwen Team, *Qwen2.5 Technical Report*, 2024 (arXiv:2412.15115)
- Hugging Face PEFT documentation
