# SquirrelGPT
**Generatively Pre-train a Transformer in 100 lines of Python**

## Overview

Most GPT codebases are practical before they are obvious. This one goes the other way: one file, standard library only, a hardcoded dataset (yes, the goal is to overfit, for educational reasons), hardcoded hyperparameters, no checkpoints, no batching, and no torch/tensorflow/numpy abstractions.

`v1.py` is [micrograd](https://github.com/karpathy/micrograd) + [microgpt](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95) (inspired by [nanoGPT](https://github.com/karpathy/nanoGPT)). Run it and watch a GPT learn a tongue twister from zero knowledge about the world. Its brain starts as random numbers.

**Companion repo: [BKerio/llm](https://github.com/BKerio/llm).** The same architecture built in PyTorch at real scale (multi-head attention, a GPT-2 sized model, quantization), with one notebook per component. SquirrelGPT lets you see every single number; `llm` shows how it is done in practice. Every section below links to the matching notebook there.

## Quick Start

```bash
python3 v1.py      # or: uv run v1.py
```

There is nothing to install and no GPU is needed. The script trains for 2,000 steps on your CPU, and every 100 steps it prints the validation loss and a 50-character sample.

## Two Ways In

**The course:** the [notebook](https://colab.research.google.com/drive/133_4cWN8nQJ-4DyAFUaz4dRMOcGccNVY?usp=sharing) (`v1.ipynb`). Same model, expanded into readable code with explanations, diagrams, and experiments. If you know basic Python (lists, loops, classes) and nothing about ML, start here. No installs, just press run.

**The trophy:** `v1.py`. The whole thing compressed to under 100 lines, comment-free. Read it *after* the notebook, as a victory lap: everything you learned, on one screen. If you put in the hours and study each line, you will have a solid mental model of how current LLMs and GPTs work.

I admire Karpathy's teaching approach, where he introduces just enough that the student's curiosity can fill in the rest. He makes learning very fun (I started with nanoGPT :D). That's the goal here too.

## LLM Architecture

Here is a bird's eye view of the whole model, from one input character to a prediction for the next one.

<p align="center">
  <img src="./images/06-full-gpt.png" width="85%" alt="SquirrelGPT full model: token and position embeddings, one transformer block, output projection, softmax">
</p>

Like every GPT, SquirrelGPT predicts **one token at a time**. Generation is a loop: predict the next character, append it to the input, and predict again.

```text
"Peter P"   →  model  →  'i'
"Peter Pi"  →  model  →  'p'
"eter Pip"  →  model  →  'e'    ← the window holds only 8 characters, so the oldest one drops off
```

## Contents

- [Code Map](#code-map)
- [Tokenization](#tokenization)
- [Token Embeddings](#token-embeddings)
- [Positional Embeddings](#positional-embeddings)
- [Self Attention Mechanism](#self-attention-mechanism)
- [Multi-Head Attention](#multi-head-attention)
- [Feedforward Neural Networks](#feedforward-neural-networks)
- [Residual Connections](#residual-connections)
- [Normalization](#normalization)
- [Transformer Block](#transformer-block)
- [GPT Model](#gpt-model)
- [Backpropagation (Autograd)](#backpropagation-autograd)
- [Cross Entropy Loss](#cross-entropy-loss)
- [Training and Generation](#training-and-generation)
- [Quantization](#quantization)
- [What Got Simplified (and Why)](#what-got-simplified-and-why)
- [What to Look For](#what-to-look-for)
- [Research Notes](#research-notes)
- [Experiments to Run](#experiments-to-run)
- [From SquirrelGPT to Frontier Models](#from-squirrelgpt-to-frontier-models)
- [How to Read v1.py](#how-to-read-v1py)
- [Going Deeper](#going-deeper)
- [References](#references)

## Code Map

Each concept, where it lives in `v1.py`, and where to see the PyTorch version in [BKerio/llm](https://github.com/BKerio/llm).

| Topic | In `v1.py` | PyTorch notebook |
|---|---|---|
| Tokenization | dataset and `characters` ([L6-8](v1.py#L6-L8)) | [01_tokenization.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/01_tokenization.ipynb) |
| Token Embeddings | `weights["token_embed"]` ([L38](v1.py#L38)) | [02_token_embeddings.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/02_token_embeddings.ipynb) |
| Positional Embeddings | `weights["position_embed"]` ([L38](v1.py#L38), [L56](v1.py#L56)) | [03_positional_embeddings.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/03_positional_embeddings.ipynb) |
| Self Attention | `gpt_forward` ([L59-64](v1.py#L59-L64)) | [04_self_attention.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/04_self_attention.ipynb) |
| Multi-Head Attention | not used (single head) | [05_multi_head_attention.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/05_multi_head_attention.ipynb) |
| Feedforward | `ff_up` / `ff_down` ([L65-66](v1.py#L65-L66)) | [06_feedforward.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/06_feedforward.ipynb) |
| Residual Connections | `residual` ([L58](v1.py#L58), [L64](v1.py#L64), [L66](v1.py#L66)) | [07_residual_connections.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/07_residual_connections.ipynb) |
| Normalization | `normalize` ([L47-49](v1.py#L47-L49)) | [08_layer_normalization.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/08_layer_normalization.ipynb) |
| Transformer Block & GPT Model | `gpt_forward` ([L55-67](v1.py#L55-L67)) | [09_transformer_block.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/09_transformer_block.ipynb) |
| Backpropagation | `Value` ([L10-33](v1.py#L10-L33)) | handled by PyTorch autograd |
| Cross Entropy Loss | `compute_loss` ([L69-74](v1.py#L69-L74)) | [10_cross_entropy_loss.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/10_cross_entropy_loss.ipynb) |
| Training and Generation | training loop ([L87-97](v1.py#L87-L97)), `generate_text` ([L76-85](v1.py#L76-L85)) | [11_training_and_generation.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/11_training_and_generation.ipynb) |
| Quantization | not used | [12_quantization.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/12_quantization.ipynb) |

## Tokenization

Tokenization splits text into small units called tokens and gives each one a numeric ID. Production LLMs use subword tokenizers such as byte-pair encoding (Sennrich et al., 2016), with vocabularies of 50,000 tokens or more (GPT-2's has 50,257). SquirrelGPT uses the simplest tokenizer possible: **one character = one token**.

The tongue twister has 24 unique characters, so the vocabulary is 24:

```text
['\n', ' ', "'", ',', '.', '?', 'A', 'I', 'P', 'W', 'a', 'c', 'd', 'e', 'f', 'h', 'i', 'k', 'l', 'o', 'p', 'r', 's', 't']

"Peter"  →  ['P', 'e', 't', 'e', 'r']  →  [8, 13, 23, 13, 21]
```

```python
characters = sorted(set(txt))                 # the vocabulary
ids = [characters.index(c) for c in txt]      # text → token IDs
```

The first 90% of the IDs are used for training; the last 10% are held out to measure validation loss.

→ PyTorch version: [01_tokenization.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/01_tokenization.ipynb)

## Token Embeddings

The ID `8` for `'P'` carries no meaning by itself. An **embedding** gives each token a vector, a list of numbers that describes its characteristics. In SquirrelGPT that is a 24×16 lookup table: one row of 16 numbers per character. The rows start random, and training moves them until similar characters behave similarly.

<p align="center">
  <img src="./images/03-token-embedding.png" width="70%" alt="Token embedding lookup">
</p>

```python
weights["token_embed"][token_id]    # → 16 numbers for this character
```

→ PyTorch version: [02_token_embeddings.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/02_token_embeddings.ipynb)

## Positional Embeddings

"Peter Piper picked" and "picked Peter Piper" contain the same characters in a different order. Attention on its own is blind to order, so the model needs another signal for **where** each token sits.

SquirrelGPT uses *learned* positional embeddings, as GPT-2 does: a second table with one 16-number row per position (8 positions), added to the token embedding.

```python
x = [a + b for a, b in zip(weights["token_embed"][token_id], weights["position_embed"][position])]
```

Many newer models (Llama, for example) use rotary embeddings (RoPE; Su et al., 2021) instead, but the job is the same.

Strictly speaking, the causal mask already leaks some order information: decoder-only models trained with no positional embeddings at all ("NoPE") still learn position (Haviv et al., 2022). Explicit position embeddings just make it much easier. Removing them is one of the [experiments](#experiments-to-run) below.

→ PyTorch version: [03_positional_embeddings.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/03_positional_embeddings.ipynb)

## Self Attention Mechanism

Self attention lets a token look back at the tokens before it and decide which ones matter. When the model sees `'i'` in `"Peter Pi"`, attending to the earlier `'P'` is what tells it a `'p'` is coming next.

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

**Step 1:** Project the current token's vector into a **query** ("what am I looking for?"), a **key** ("what do I contain?") and a **value** ("what do I pass on?") using three 16×16 weight matrices.

**Step 2:** Score every past token with a dot product between the query and its key.

**Step 3:** Scale the scores by $1/\sqrt{d_k}$. Here $d_k = 16$, so every score is divided by 4. Why: if the 16 entries of $q$ and $k$ are roughly independent with variance 1, their dot product has variance 16. Dividing by $\sqrt{16}$ brings it back to about 1, so the softmax does not saturate into a near one-hot distribution whose gradients vanish (Vaswani et al., 2017).

**Step 4:** Apply softmax so the scores become weights that sum to 1.

**Step 5:** Blend the past tokens' values with those weights, then pass the result through one more 16×16 projection (`attn_out`).

<p align="center">
  <img src="./images/11-attention-one-token.png" width="95%" alt="Attention for one token: query, scores against cached keys, softmax, weighted sum of values">
</p>

In `v1.py` those five steps are lines 59 to 64:

```python
q, k, v = [linear(x, weights[f"layer{i}.{c}"]) for c in ["query", "key", "value"]]                          # step 1
key_cache[i], value_cache[i] = key_cache[i] + [k], value_cache[i] + [v]
attention_scores = [sum((q[j] * key_cache[i][t][j] for j in range(embed_dim)), Value(0)) * (embed_dim**-0.5)  # steps 2-3
                    for t in range(len(key_cache[i]))]
attention_weights = softmax(attention_scores)                                                                  # step 4
attended = [sum((attention_weights[t] * value_cache[i][t][j] for t in range(len(value_cache[i]))), Value(0))   # step 5
            for j in range(embed_dim)]
x = [a + b for a, b in zip(linear(attended, weights[f"layer{i}.attn_out"]), residual)]
```

### Causal masking, without a mask

A language model must not peek at future tokens. When a whole sequence is processed at once (as in PyTorch), this is done with a triangular mask that sets future scores to $-\infty$ before the softmax:

$$\begin{bmatrix}
1 & 0 & 0 & 0 & 0 \\
1 & 1 & 0 & 0 & 0 \\
1 & 1 & 1 & 0 & 0 \\
1 & 1 & 1 & 1 & 0 \\
1 & 1 & 1 & 1 & 1
\end{bmatrix}$$

SquirrelGPT processes **one token at a time**. Each token appends its key and value to `key_cache` / `value_cache`, and its query only scores what is already in the cache. The future is not masked; it simply has not been computed yet. The result is identical to the mask.

This is the same data structure as the **KV cache** that production LLMs use to avoid recomputing past keys and values while generating. One honest difference: `generate_text` rebuilds the cache for every new character. The 8-character window slides and every position is renumbered from 0, so old keys no longer match their positions. Production models keep the cache between steps.

→ PyTorch version: [04_self_attention.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/04_self_attention.ipynb)

## Multi-Head Attention

SquirrelGPT uses **one** attention head over all 16 dimensions. That is enough to learn which earlier characters predict the next one.

Real GPTs split the embedding into several smaller heads that run in parallel, so different heads can track different relationships (grammar, meaning, long-range structure). The head outputs are concatenated and mixed by a final linear layer. GPT-2 small uses 12 heads of 64 dimensions each.

→ PyTorch version: [05_multi_head_attention.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/05_multi_head_attention.ipynb)

## Feedforward Neural Networks

Attention moves information *between* tokens. The feedforward network then processes each token *on its own*, so it can turn the gathered context into useful features.

It is two linear layers with an activation in between, temporarily expanding the hidden size by 4×:

```text
16  →  Linear (ff_up)  →  64  →  ReLU  →  Linear (ff_down)  →  16
```

```python
ff_hidden = [h.relu() for h in linear(normalize(x), weights[f"layer{i}.ff_up"])]     # 16 → 64, ReLU
x = [a + b for a, b in zip(linear(ff_hidden, weights[f"layer{i}.ff_down"]), x)]       # 64 → 16, plus residual
```

GPT-2 uses GELU (Hendrycks & Gimpel, 2016) instead of ReLU; newer models use SwiGLU (Shazeer, 2020) or Mixture-of-Experts layers (Fedus et al., 2021).

→ PyTorch version: [06_feedforward.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/06_feedforward.ipynb)

## Residual Connections

Deep networks are hard to train: the learning signal can fade (vanish) or blow up (explode) as it travels backward through many layers. Residual (skip) connections (He et al., 2016) add the input of a layer back onto its output, so the layer only has to learn a *change* to its input:

$$\text{Output} = x + \text{Sublayer}(x)$$

`v1.py` has two per block: one around attention (`residual, x = x, normalize(x)` saves the input, which is added back after `attn_out`) and one around the feedforward network.

You can see why they help in the autograd engine: `__add__` has a local gradient of `1` for both inputs, so the gradient flows through the skip path unchanged.

Interpretability researchers call this running sum the **residual stream**. Every sublayer reads from it and writes an update back into it, and the output layer reads the final result (Elhage et al., 2021). In SquirrelGPT the stream is 16 numbers wide, small enough to print and inspect at every step.

→ PyTorch version: [07_residual_connections.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/07_residual_connections.ipynb)

## Normalization

As numbers pass through layers, they can grow too large or shrink too small, which makes training unstable. Normalization rescales each token's vector to a steady size.

GPT-2 uses **LayerNorm** (Ba et al., 2016), which subtracts the mean and divides by the standard deviation. SquirrelGPT uses the simpler **RMSNorm** (Zhang & Sennrich, 2019; the kind Llama uses), which skips the mean and only divides by the root mean square:

$$\hat{x}_i = \frac{x_i}{\sqrt{\frac{1}{n}\sum_j x_j^2 + \epsilon}}$$

```python
def normalize(x):
    mean_squared = sum((xi * xi for xi in x), Value(0)) * (1 / len(x))
    return [xi * ((mean_squared + 1e-5) ** -0.5) for xi in x]
```

It is applied three times: after the embeddings, before attention, and before the feedforward network. Unlike production models, it has no learnable scale. GPT-2 also applies one final norm just before the output layer; SquirrelGPT does not, so the block's output goes straight into `output_proj`.

→ PyTorch version: [08_layer_normalization.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/08_layer_normalization.ipynb)

## Transformer Block

A transformer block combines everything above.

<p align="center">
  <img src="./images/05-gpt-block.png" width="55%" alt="Transformer block: normalize, attention, add, normalize, feedforward, add">
</p>

The flow through the block (the "pre-norm" layout used by GPT-2 and later models):

- **Normalize** the input.
- **Self attention:** the token gathers information from itself and earlier tokens.
- **Add residual:** the block's input is added back.
- **Normalize** again.
- **Feedforward:** each token is processed on its own (16 → 64 → 16).
- **Add residual:** the vector from before the second normalize is added back.

The original Transformer normalized *after* each residual add ("post-norm"). Normalizing *before* each sublayer keeps the residual path clean and trains more stably in deep stacks (Xiong et al., 2020).

There is no dropout. Dropout fights overfitting, and here overfitting (memorizing the tongue twister) is the goal.

Real GPTs stack many blocks (`num_layers`). SquirrelGPT uses one; change `num_layers` to stack more.

→ PyTorch version: [09_transformer_block.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/09_transformer_block.ipynb)

## GPT Model

`gpt_forward` is the whole model: embeddings, transformer block(s), and an output projection that turns 16 numbers into 24 scores (logits), one per character.

```text
Input character + position
        ↓
Token embedding + Position embedding
        ↓
Normalize
        ↓
Transformer block ×1
        ↓
Output projection (16 → 24 logits)
        ↓
Softmax → probability of each next character
```

### Parameters

| Parameter | SquirrelGPT | GPT-2 small ([notebook 09](https://github.com/BKerio/llm/blob/master/notebooks/09_transformer_block.ipynb)) |
|---|---|---|
| `vocab_size` | 24 (characters) | 50,257 (BPE tokens) |
| `context_length` | 8 | 1,024 |
| `embed_dim` | 16 | 768 |
| attention heads | 1 | 12 |
| `num_layers` | 1 | 12 |
| feedforward hidden size | 64 (4 × 16) | 3,072 (4 × 768) |
| total parameters | **3,968** | ~124M |

Where the 3,968 parameters live (there are no biases):

| Component | Shape | Count |
|---|---|---|
| Token embedding | 24 × 16 | 384 |
| Position embedding | 8 × 16 | 128 |
| Attention (query, key, value, out) | 4 × 16 × 16 | 1,024 |
| Feedforward (up, down) | 2 × 64 × 16 | 2,048 |
| Output projection | 24 × 16 | 384 |

GPT-2 reuses its token-embedding matrix as the output projection ("weight tying"; Press & Wolf, 2017), which is part of how it stays at ~124M. SquirrelGPT keeps `token_embed` and `output_proj` separate.

## Backpropagation (Autograd)

This is the part PyTorch normally hides, and the reason SquirrelGPT exists. To learn, the model needs to know how much each of its 3,968 numbers contributed to the loss. That number is the **gradient**.

Every number in `v1.py` is a `Value`. Each `Value` remembers the values it was made from (`children`) and the local derivative with respect to each (`local_grads`):

```python
def __mul__(self, b):    # z = a * b
    return Value(self.data * b.data, (self, b), (b.data, self.data))    # dz/da = b, dz/db = a
```

Every `Value` is recorded on a global `tape` in the order it was created. `backward()` walks the tape in reverse and applies the **chain rule**: each child's gradient grows by its local gradient times its parent's gradient.

<p align="center">
  <img src="./images/01-computation-graph.png" width="48%" alt="Computation graph">
  <img src="./images/02-chain-rule.png" width="48%" alt="Chain rule">
</p>

In PyTorch, `loss.backward()` does the same thing on whole tensors at once instead of one scalar at a time.

## Cross Entropy Loss

To train, we need one number that says how wrong the model is. The targets are the inputs shifted by one position, so every position learns to predict the character that comes after it:

```text
input:   P  e  t  e  r     P  i
target:  e  t  e  r     P  i  p
```

**Cross entropy loss** is the average of −log(probability the model gave to the correct next character). A confident correct prediction gives a loss near 0; a confident wrong one gives a large loss.

```python
probs = softmax(gpt_forward(token_sequence[position], position, key_cache, value_cache))
total_loss = total_loss + probs[token_sequence[position + 1]].log() * -1
```

A sanity check: before training, the model guesses roughly evenly among 24 characters, so the loss should start near ln(24) ≈ 3.18.

The loss is measured in **nats** (natural log). Researchers often report it in two other forms:

- **Perplexity** = $e^{\text{loss}}$, the effective number of characters the model is torn between. A loss of 0.5 is a perplexity of 1.65.
- **Bits per character** = loss / ln 2, the usual unit for character-level models. A loss of 0.5 is 0.72 bits per character.

No model can reach 0 on this data, because some contexts are genuinely ambiguous. [Research Notes](#research-notes) computes the exact floor.

→ PyTorch version: [10_cross_entropy_loss.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/10_cross_entropy_loss.ipynb)

## Training and Generation

<p align="center">
  <img src="./images/07-training-loop.png" width="70%" alt="Training loop: forward, loss, backward, update">
</p>

Every training step repeats four things:

1. **Forward:** pick a random 9-character window from the training data (8 inputs, 8 shifted targets) and run the model.
2. **Loss:** compute the cross entropy.
3. **Backward:** `current_loss.backward()` fills in every gradient.
4. **Update:** nudge every parameter with a compact RMSprop-like rule:

$$m \leftarrow 0.99\,m + 0.01\,g^2 \qquad w \leftarrow w - \eta\,\frac{g}{\sqrt{m} + 10^{-8}} \qquad \eta = 0.01$$

Dividing by $\sqrt{m}$ gives every parameter a similar step size, whether its gradients are large or tiny (the idea behind RMSprop; Tieleman & Hinton, 2012). That is what lets this tiny model learn quickly without a scary optimizer. Production models use AdamW (Kingma & Ba, 2015; Loshchilov & Hutter, 2019).

A detail worth noticing: unlike Adam, this optimizer has no **bias correction**. `m` starts at 0, so on the first step $\sqrt{m} = 0.1\,|g|$ and every weight moves by 0.1. That is ten times the learning rate, and larger than the 0.08 scale the weights were initialized with. The effective step settles toward $\eta$ over the first few hundred steps as `m` warms up. Adam removes this effect by dividing `m` by $1 - 0.99^t$.

There is no batching: one window per step, 2,000 steps. Every 100 steps the script averages the loss over a few validation windows and generates a sample.

**Generation** starts from the prompt `"Peter Piper "`, runs the last 8 characters through the model, turns the logits into probabilities with softmax, and **samples** the next character with `random.choices`. It appends that character and repeats 50 times. Sampling (rather than always taking the most likely character) is why two runs can produce different text. Greedy decoding, temperature and top-k sampling are covered in notebook 11.

→ PyTorch version: [11_training_and_generation.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/11_training_and_generation.ipynb)

## Quantization

SquirrelGPT has 3,968 parameters, so there is nothing to shrink. Real models store billions of weights as 32-bit or 16-bit floats. Quantization stores them with fewer bits (8-bit or 4-bit integers) plus a small scale factor:

$$\text{scale} = \frac{\max |w|}{127} \qquad q = \text{round}\left(\frac{w}{\text{scale}}\right) \qquad w \approx q \cdot \text{scale}$$

This is how large LLMs run on a single GPU or a laptop (llama.cpp / GGUF, GPTQ, AWQ, bitsandbytes).

→ PyTorch version: [12_quantization.ipynb](https://github.com/BKerio/llm/blob/master/notebooks/12_quantization.ipynb)

## What Got Simplified (and Why)

To keep the core ideas bare, every component is the simplest version that still works. You get a few lines of code to understand very deeply, and nothing else.

| Component | SquirrelGPT | Production GPTs | Learn it in |
|---|---|---|---|
| Tokenizer | one character = one token | BPE subwords | [01](https://github.com/BKerio/llm/blob/master/notebooks/01_tokenization.ipynb) |
| Positions | learned table, 8 positions | learned or RoPE | [03](https://github.com/BKerio/llm/blob/master/notebooks/03_positional_embeddings.ipynb) |
| Attention | one causal head | many heads in parallel | [05](https://github.com/BKerio/llm/blob/master/notebooks/05_multi_head_attention.ipynb) |
| Feedforward | ReLU MLP | GELU / SwiGLU MLP, sometimes MoE | [06](https://github.com/BKerio/llm/blob/master/notebooks/06_feedforward.ipynb) |
| Normalization | RMSNorm, no learnable scale | LayerNorm / RMSNorm with learnable scale | [08](https://github.com/BKerio/llm/blob/master/notebooks/08_layer_normalization.ipynb) |
| Regularization | none (overfitting is the goal) | dropout, weight decay | [09](https://github.com/BKerio/llm/blob/master/notebooks/09_transformer_block.ipynb) |
| Autograd | scalar `Value` objects | tensor autograd on GPU | [11](https://github.com/BKerio/llm/blob/master/notebooks/11_training_and_generation.ipynb) |
| Optimizer | RMSprop-like | AdamW | [11](https://github.com/BKerio/llm/blob/master/notebooks/11_training_and_generation.ipynb) |
| Batching | one window per step | large batches | [11](https://github.com/BKerio/llm/blob/master/notebooks/11_training_and_generation.ipynb) |
| Learning-rate schedule | constant | warmup, then decay |  |
| Output layer | separate from the embeddings | often tied to the embeddings |  |
| Numeric precision | 64-bit Python floats | bf16 mixed precision, sometimes FP8 |  |
| Data | 197 characters | trillions of tokens |  |

Val loss is printed alongside streamed sample text so you can *feel* the model getting better, not just read a number.

## What to Look For

At the beginning, the output is mostly garbage.

As training continues, the model starts to recover:

- repeated letter patterns
- the phrase `Peter Piper`
- fragments of `pickled peppers`
- the rhyme's line rhythm

Here is real output from one run (the seed is fixed, so yours should look similar):

```text
step 0: val 3.2339
Peter Piper '
sa'kIIeWkpp
ep.sci.,cpk
e osseIh,?s?ikp.tdclsi
i

step 100: val 0.8729
Peter Piper peipeledepercked of of peckled a pe'r Pe's peded o

step 300: val 0.5209
Peter Piper pipicker pickeds per pickicked per picked of picki

step 2000: val 0.5555
Peter Piper Pick of picked pepe pppers Peter picked pepers pic
```

The step 0 loss of 3.23 is right where random guessing among 24 characters lands (ln 24 ≈ 3.18). After about step 300 the val loss stops improving and bounces between 0.37 and 0.77. [Research Notes](#research-notes) looks at why.

Because the model is tiny and the context is only eight characters, it never becomes clean or robust. That limitation is part of the lesson.

## Research Notes

The sections above explain *what* the model does. This one reviews the run the way you would review any training run in a research lab: put the numbers in context, work out the best possible result, and check what the evaluation actually measures. Every number here comes from `v1.py`, from the run above (seed 67, 2,001 steps), or from a cited paper.

### Scale in perspective

| Quantity | SquirrelGPT | Reference point |
|---|---|---|
| Parameters | 3,968 | GPT-2 small: ~124M. GPT-3: 175B (Brown et al., 2020) |
| Unique training tokens | 177 characters | LLaMA: 1.0 to 1.4 trillion tokens (Touvron et al., 2023) |
| Parameters per training token | ~22 | compute-optimal is ~20 *tokens* per parameter (Hoffmann et al., 2022) |
| Passes over the training data | ~90 (2,001 steps × 8 predictions ÷ 177) | large pretraining runs see most of their data once or a few times |
| Training compute | ≈ 6·N·D ≈ 3.8 × 10⁸ FLOPs (Kaplan et al., 2020) | GPT-3: ≈ 3.1 × 10²³ FLOPs, about 10¹⁵ times more |

SquirrelGPT sits roughly 450× on the over-parameterized side of compute-optimal and loops over its data about 90 times. That guarantees memorization, which is the point: you can watch every mechanism work on a problem small enough to solve. It also means lessons about *generalization* do not transfer from this run. The arithmetic itself would take a modern GPU microseconds; here it takes minutes because every multiply is a Python object with its own gradient bookkeeping.

### The loss floor

Before asking how well the model did, ask how well *any* model could do. The training data is tiny and fixed, so the floor can be computed exactly.

`v1.py` trains on random 9-character windows, and at position *p* the model has seen only the *p* + 1 characters before it in that window. For each position, take the true distribution of next characters given that context and measure its entropy. Averaged over positions, that is the lowest training loss any model can reach:

| Context length | Best possible training loss |
|---|---|
| 8 (as shipped) | 0.208 nats (0.30 bits per character) |
| 16 | 0.122 nats (0.18 bits per character) |

Per position, with context 8: 0.875, 0.410, 0.164, 0.059, 0.059, 0.031, 0.031, 0.036 nats.

Two things stand out:

- **Most of the irreducible loss sits at the start of each window.** At position 0 the model has seen one character, and after a lone `p` the next character could be `i`, `e` or `p`. Doubling the context to 16 lowers the floor mainly because a larger share of positions get a long context, not because long contexts get better: positions 5 and beyond stay near 0.03 either way.
- **Some ambiguity no window can resolve.** In the training text, ` pickled peppers` is followed by `.`, ` `, `,` and ` ` again. The 24 characters before each of those are identical, so no model with an 8- or 16-character context can tell them apart.

Scoring the three validation windows with the ideal predictor for the training data gives a best possible val loss of **0.164 nats**. This run's val loss stops improving after about 300 steps, bounces between 0.37 and 0.77, and ends at 0.56. The model sits roughly 0.4 nats above its floor, so there is real headroom. A likely cause is optimization noise: one window per step at a constant learning rate means the weights never settle. That is a hypothesis, not a result. Testing it is the first [experiment](#experiments-to-run) below.

<details>
<summary>Script used to compute the floor (standard library, prints <code>0.208 0.122</code>)</summary>

```python
import math
from collections import Counter, defaultdict

txt = "Peter Piper picked a peck of pickled peppers.\nA peck of pickled peppers Peter Piper picked.\nIf Peter Piper picked a peck of pickled peppers,\nWhere's the peck of pickled peppers Peter Piper picked?\n"
train = txt[: int(len(txt) * 0.9)]

def loss_floor(data, ctx):
    windows = [data[s : s + ctx + 1] for s in range(len(data) - ctx)]  # every window v1.py can sample
    total = 0.0
    for p in range(ctx):  # position p predicts w[p + 1] from w[: p + 1]
        nexts = defaultdict(Counter)
        for w in windows:
            nexts[w[: p + 1]][w[p + 1]] += 1
        total += sum(-k * math.log(k / sum(c.values())) for c in nexts.values() for k in c.values()) / len(windows)
    return total / ctx

print(f"{loss_floor(train, 8):.3f} {loss_floor(train, 16):.3f}")
```

</details>

### How honest is the validation loss?

- **Every validation window is in the training data.** The validation split is the last 20 characters, `Peter Piper picked?\n`. The loss is scored on three windows (`Peter Pip`, `r Piper p`, `per picke`), and all three appear word for word in the training text. So val loss here measures how well the model memorized a phrase it trained on, not how well it generalizes. That is fine for a model built to overfit. In real research it would be train/test contamination, and the number would not count as a generalization result.
- **One character is never learned.** `?` appears only in the validation tail, so during training it only ever shows up as a wrong answer. In this run, no sample after step 0 contains a question mark. Real evaluations meet the same problem as *distribution shift*: test data containing things the training data never showed.
- **One seed, three windows.** Between consecutive checks, val loss moved by as much as 0.30 (0.43 at step 900, 0.73 at step 1000) while nothing about the setup changed. Differences smaller than that between two runs are not evidence. Before claiming a change helps, run several seeds and compare the spread, not single numbers.

## Experiments to Run

Each experiment is a small edit to `v1.py`. Write down your prediction before running it, use at least three seeds (change `random.seed(67)`), and compare against the loss floor above. Results are left out on purpose: they are yours to find.

| # | Question | Change in `v1.py` | What to watch |
|---|---|---|---|
| 1 | Is the plateau optimization noise? | Decay the learning rate: use `learning_rate * (1 - step / 2001)` in the update | Does val loss move toward the 0.164 floor and stop bouncing? |
| 2 | Does the missing bias correction matter? | Use `p.m / (1 - 0.99 ** (step + 1))` inside the square root | Loss over the first 100 steps |
| 3 | Does a causal model need position embeddings? | Remove the `position_embed` term from the first line of `gpt_forward` | Final loss and samples (compare with Haviv et al., 2022) |
| 4 | What does a second layer buy? | `num_layers = 2` | Loss vs. the floor. Induction heads, the circuit behind in-context copying, need at least two attention layers (Olsson et al., 2022) |
| 5 | How much does context help? | `context_length = 16` | Loss vs. the 16-character floor of 0.122 nats |
| 6 | Why scale the attention scores? | Remove `* (embed_dim**-0.5)` | Attention weights saturating; training stability |
| 7 | Why residual connections? | Keep only the sublayer output instead of `a + b` (try with `num_layers = 2` or more) | Does training still converge? |
| 8 | Why normalize? | Make `normalize` return `x` unchanged | Stability of the loss curve |

## From SquirrelGPT to Frontier Models

The core loop does not change at the frontier: tokens in, next-token probabilities out, cross-entropy loss, gradients, an adaptive optimizer. What changes, based on what labs and open-model teams have published:

- **Data.** Trillions of tokens, filtered, deduplicated and mixed from many sources (Touvron et al., 2023), and checked for contamination against evaluation sets: the exact problem our validation split has.
- **Architecture.** The same block with refinements: RoPE positions, SwiGLU feedforward layers, RMSNorm, grouped-query attention to shrink the KV cache (Ainslie et al., 2023), and in some models Mixture-of-Experts layers.
- **Optimization.** AdamW, learning-rate warmup and decay, large batches, gradient clipping, and mixed-precision arithmetic (Micikevicius et al., 2018).
- **Scale.** Model size and token budget are planned from scaling laws fitted on many small runs (Kaplan et al., 2020; Hoffmann et al., 2022). Careful small experiments, like the ones above, are how large runs get planned.
- **Systems.** Thousands of accelerators working together, with the model and the data split across them (data, tensor and pipeline parallelism).
- **Post-training.** A pretrained model only continues text. Turning it into an assistant takes supervised fine-tuning and reinforcement learning from human or AI feedback (Ouyang et al., 2022; Bai et al., 2022).
- **Evaluation and safety.** Held-out benchmarks, red-teaming, and interpretability research that studies the residual stream and attention circuits (Elhage et al., 2021; Olsson et al., 2022): the same objects you can inspect by hand in SquirrelGPT's 3,968 weights.

## How to Read v1.py

Read it in this order:

1. dataset and hyperparameters ([L6-8](v1.py#L6-L8))
2. `Value`, the autograd engine ([L10-33](v1.py#L10-L33))
3. `linear`, `normalize`, `softmax` ([L44-53](v1.py#L44-L53))
4. `gpt_forward` ([L55-67](v1.py#L55-L67))
5. `compute_loss` ([L69-74](v1.py#L69-L74))
6. `generate_text` ([L76-85](v1.py#L76-L85))
7. the training loop at the bottom ([L87-97](v1.py#L87-L97))

If you understand those seven pieces, you understand the whole project.

## Going Deeper

- **The PyTorch version:** [BKerio/llm](https://github.com/BKerio/llm) rebuilds every component here with PyTorch tensors, one notebook per topic, up to a GPT-2 sized model, training, generation and quantization. Read it after SquirrelGPT to see how the same ideas look at real scale.
- **Backprop on a whiteboard:** I have a whiteboard explanation of backprop for the simplest neural net (an MLP) [here](https://youtu.be/0dbihoMRuyg?si=CvXDG6BC8khGcxoT). I made it to teach myself how backprop works. I knew I understood it fully when I could explain it to an audience on a whiteboard.
- **Real scale with PyTorch:** my [LLMs from scratch course](https://youtu.be/UU1WVnMk4E8?si=RTKgM3YJNJSwsHz3) (freeCodeCamp). I built it as I was learning how the models work, so it's specifically optimized for the concepts that were hard for me when I started out. PyTorch and numpy.
- **Make it fast:** SquirrelGPT runs purely on CPU with extremely slow, unoptimized code. Once the GPT mental model is hammered out, my free [CUDA kernel programming course (12 hrs)](https://youtu.be/86FAWCzIe_4?si=QJQ4tA1jY9HtpCyA) (500K+ views) goes deep on GPU performance. Requires fluency in C and Python. Almost all of AI infra and performance work in the world happens in CUDA.

## References

- Ainslie et al. (2023). [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)
- Ba, Kiros & Hinton (2016). [Layer Normalization](https://arxiv.org/abs/1607.06450)
- Bai et al. (2022). [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073)
- Brown et al. (2020). [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (GPT-3)
- Elhage et al. (2021). [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
- Fedus, Zoph & Shazeer (2021). [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)
- Haviv et al. (2022). [Transformer Language Models without Positional Encodings Still Learn Positional Information](https://arxiv.org/abs/2203.16634)
- He et al. (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- Hendrycks & Gimpel (2016). [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415)
- Hoffmann et al. (2022). [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (Chinchilla)
- Kaplan et al. (2020). [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- Kingma & Ba (2015). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)
- Loshchilov & Hutter (2019). [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) (AdamW)
- Micikevicius et al. (2018). [Mixed Precision Training](https://arxiv.org/abs/1710.03740)
- Olsson et al. (2022). [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895)
- Ouyang et al. (2022). [Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155)
- Press & Wolf (2017). [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859)
- Radford et al. (2019). [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2)
- Sennrich, Haddow & Birch (2016). [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)
- Shazeer (2020). [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
- Su et al. (2021). [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- Tieleman & Hinton (2012). [Lecture 6.5: RMSprop](https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf), Neural Networks for Machine Learning
- Touvron et al. (2023). [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)
- Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Xiong et al. (2020). [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)
- Zhang & Sennrich (2019). [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)

## Contributing

Improvements and fixes are welcome:

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/YourTopic`.
3. Make your change. Keep `v1.py` under 100 lines and standard-library only; explanations belong in the notebook.
4. Commit your changes: `git commit -m 'Describe your change'`.
5. Push your branch: `git push origin feature/YourTopic`.
6. Open a pull request.

---

⭐️ If you find this repository helpful, please consider giving it, and [BKerio/llm](https://github.com/BKerio/llm), a star!

Keywords: AI, Machine Learning, Deep Learning, GPT, Transformers, Autograd, Backpropagation, LLMs, Python
