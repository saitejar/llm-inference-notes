# Life of a Token

## Goal

This note explains, step by step, how a prompt becomes the next token. We do it with **real math** — not metaphor alone — by walking through one tiny transformer layer where the important matrices and intermediate values are small enough to inspect by hand.

You will manually work through the main operations: lookups, [matrix multiplications](https://docs.pytorch.org/docs/stable/generated/torch.matmul.html), attention, softmax, and the final vocabulary projection. By the end, it should be clear how the next token (or word, in our simplified setup) gets generated from the numbers.

The prompt is:

```text
data flows through hot cache
```

The next token selected by this tiny model will be:

```text
fast
```

This is not a trained production model. It is a small numeric model designed so the main data flow fits on the page.

After the walkthrough, we motivate the optimizations used in production inference — the [key-value cache](https://huggingface.co/docs/transformers/en/cache_explanation), often shortened to `KV cache`, prefill vs decode, and the rest. The goal is not just to list those tricks, but to leave you able to reason your way to them yourself, because you have already seen where the expensive work actually happens in the math.

## Simplifying Assumptions for Readers

To keep the arithmetic readable, this note makes a few deliberate simplifications:

- **One word, one token.** In real models, [tokenizers](https://huggingface.co/docs/transformers/en/main_classes/tokenizer) often split words into subwords or merge punctuation with adjacent text. Here, each word in the prompt is treated as exactly one token.
- **Token → ID lookup.** Every token maps to an integer **token ID** in a **vocabulary** dictionary. The model never sees raw text; it sees these IDs.
- **Tiny vocabulary.** This toy model has only **8** tokens. Production models typically have vocabularies on the order of **100,000** entries.
- **Tiny embeddings.** Each token ID maps to an embedding vector of length **4**. Real models use much larger embedding dimensions (often 768, 4096, or more).
- **Hidden size = embedding size.** In this note, every token row has `4` numbers. Production models often use thousands of numbers per token row. The important simplification: the row width stays the same as data flows through the transformer block.
- **Skip attention heads for now.** Real models often split attention into multiple heads. This note uses one attention path only. After this walkthrough, multi-head attention is much easier to read about later.
- **One layer = one block, repeated in sequence.** In the diagram, each "Transformer Block" (attention → MLP) is **one layer**. "32 layers" means that identical block runs 32 times back-to-back — `X0 → block → X1 → block → … → X32` — with a fresh set of weights each time. This note uses **1 layer**.
- **Normalization is acknowledged, not hand-computed.** Production transformer blocks use normalization around the residual path. Here we name it when reading the diagram, but keep the toy arithmetic focused on attention, the multilayer perceptron, and next-token scoring.

The tokenizer fixes which tokens exist; the **embedding vector for each ID is learned during training** — random at first, then nudged alongside all other weights as the model learns next-token prediction. At inference we only look up that frozen table. This note uses hand-picked values instead.

Each model has its own vocab and embedding table — not portable across models. Open-weight checkpoints include the table; closed APIs do not.

## The Diagram I Never Understood

I've seen this diagram dozens of times — papers, blog posts, conference slides. I nodded along. I did not understand it.

It looks simple: boxes and arrows. Every box hides a matrix multiply, a lookup, or a serving-time trick the picture never labels.

Here is the standard decoder-only LLM block diagram. We use **one tiny example** throughout this note — same prompt, same vocabulary, same small shapes.

**Running example**

```text
Prompt:  data flows through hot cache
Tokens:  T1      T2     T3        T4   T5
         data    flows  through   hot  cache
IDs:     1       2      3         4    5

Vocab: 8 tokens total (IDs 0–7)
Hidden size: 4 numbers per token
Layers: 1
Attention: one score grid
```

**The diagram**

```text
              "data flows through hot cache"
                          │
                     tokenizer
                          │
              Token IDs: [1, 2, 3, 4, 5]     shape [5]
                          │
              ┌───────────▼───────────┐
              │  Token Embedding      │     table [8, 4]
              │  (+ position, often)  │  →  states [5, 4]
              └───────────┬───────────┘
                          │
         ┌────────────────▼────────────────┐
         │      TRANSFORMER BLOCK × 1      │
         │  ┌──────────────────────────┐   │
         │  │     Self-Attention        │   │
         │  └────────────┬─────────────┘   │
         │               │  Add (+ optional Norm) │
         │  ┌────────────▼─────────────┐   │
         │  │   Feed Forward (MLP)     │   │
         │  └────────────┬─────────────┘   │
         │               │  Add (+ optional Norm) │
         └────────────────┬──────────────────┘
                          │
              ┌───────────▼───────────┐
              │ Vocabulary Projection │  →  logits [8]
              └───────────┬───────────┘
                          │ softmax
              ┌───────────▼───────────┐
              │   next token: fast    │  T6, ID 6
              └───────────────────────┘
```

We peel it top to bottom. After Peel 3, the concept is complete: one transformer block takes `X0 [5,4]` and produces `X1 [5,4]`. Then we use the final row of `X1` to score the vocabulary, pick `fast`, and motivate the inference optimizations that make repeated token generation cheaper.

### Peel 1: Text → Token IDs

**The box says:** `Token IDs [5]`

**What I thought:** The model reads English.

**What actually happens:** A tokenizer maps text to integers. The model never sees the string `cache` — it sees the integer `5`.

```text
"data flows through hot cache"
              ↓ tokenizer
        [1, 2, 3, 4, 5]
```

```text
  text string          vocab IDs (what the model sees)
 ┌─────────────────┐       ┌───┬───┬───┬───┬───┐
 │ data flows ...  │  ──►  │ 1 │ 2 │ 3 │ 4 │ 5 │   shape [5]
 └─────────────────┘       └───┴───┴───┴───┴───┘
   T1   T2  T3 T4 T5         T1  T2  T3 T4 T5
```

| position | token text | token ID |
|---|---|---:|
| T1 | `data` | 1 |
| T2 | `flows` | 2 |
| T3 | `through` | 3 |
| T4 | `hot` | 4 |
| T5 | `cache` | 5 |

Shape: `[5]` — five integers, not five strings.

Our vocabulary has only **8** entries (IDs `0`–`7`). A production model might have ~100,000. The mechanism is identical: text becomes a list of integers the model can index into tables with.

| token ID | token text |
|---:|---|
| 0 | `<bos>` |
| 1 | `data` |
| 2 | `flows` |
| 3 | `through` |
| 4 | `hot` |
| 5 | `cache` |
| 6 | `fast` |
| 7 | `.` |

`<bos>` is "beginning of sequence." It is in the vocabulary but not in this prompt.

### Peel 2: Token Embedding → `[5, 4]`

**The box says:** `Token Embedding` → hidden states

Each token ID looks up a row in an [embedding table](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html) — a vector of numbers learned during training.

```text
embedding_table: [8, 4]
```

8 rows (one per vocab token), 4 numbers per row. Token ID `i` → row `i`.

For our prompt:

```text
ID 1 → [0.20, 0.10, 0.00, 0.30]   ← T1 data
ID 2 → [0.00, 0.40, 0.10, 0.20]   ← T2 flows
ID 3 → [0.30, 0.00, 0.50, 0.10]   ← T3 through
ID 4 → [0.40, 0.20, 0.20, 0.00]   ← T4 hot
ID 5 → [0.10, 0.50, 0.30, 0.40]   ← T5 cache
```

Stack those five rows:

```text
hidden_states X0: [5, 4]
```

**Lookup visual**

```text
  embedding_table [8 × 4]                 gather rows for prompt
 ┌────┬──────────────────────────┐              │
 │ 0  │ <bos>    ·  ·  ·  ·      │              │
 │ 1  │ data   [0.20 0.10 0.00 0.30] ◄── ID 1 ───┤
 │ 2  │ flows  [0.00 0.40 0.10 0.20] ◄── ID 2 ───┤
 │ 3  │ through[0.30 0.00 0.50 0.10] ◄── ID 3 ───┼──►  X0  [5 × 4]
 │ 4  │ hot    [0.40 0.20 0.20 0.00] ◄── ID 4 ───┤      ┌─────────────┐
 │ 5  │ cache  [0.10 0.50 0.30 0.40] ◄── ID 5 ───┘      │ row = token │
 │ 6  │ fast     ·  ·  ·  ·      │                       └─────────────┘
 │ 7  │ .        ·  ·  ·  ·      │
 └────┴──────────────────────────┘
```

| position | d1 | d2 | d3 | d4 |
|---|---:|---:|---:|---:|
| T1 `data` | 0.20 | 0.10 | 0.00 | 0.30 |
| T2 `flows` | 0.00 | 0.40 | 0.10 | 0.20 |
| T3 `through` | 0.30 | 0.00 | 0.50 | 0.10 |
| T4 `hot` | 0.40 | 0.20 | 0.20 | 0.00 |
| T5 `cache` | 0.10 | 0.50 | 0.30 | 0.40 |

Each row is one token's **hidden state** — a numeric stand-in for that token at this stage. Columns `d1`–`d4` are just labels for the four dimensions.

The point: each token becomes a vector. Production systems may add extras on top (e.g. positional encoding so that order matters).

**Scale note:** same operation at production size — table `[50000, 4096]`, prompt `[5, 4096]`.

### Peel 3: The Transformer Block

**The box says:** one big repeated block — self-attention, add the input back, feed-forward neural network, add the input back again.

#### A Few Words That Confused Me

Most people have a rough picture of a **neural network**: nodes, edges, learned weights, data flows through, numbers come out. That picture is still correct here — but the transformer diagram hides almost all of it behind a few opaque labels.

**MLP (Feed Forward neural network)** — this *is* the familiar thing. A small neural network applied to each token row: multiply by a weight matrix, apply a nonlinearity, multiply by another weight matrix. Nodes and weights, just written as matrices instead of drawn as circles. If the name "MLP" means nothing, read it as **"the normal neural net bit."**

**Attention** — also just matrices, but the diagram collapses **four** of them into one box. The original transformer paper describes this as [scaled dot-product attention](https://arxiv.org/abs/1706.03762). This note uses one attention path and skips the multi-head version. For inference, think of attention as four weight matrices learned during training — frozen lookup-and-multiply tables, same as any other model weights. The names matter later; for now, just know there are **four**:

```text
Wq   — matrix 1    [4, 4]     (production: [4096, 4096])
Wk   — matrix 2    [4, 4]     (production: [4096, 4096])
Wv   — matrix 3    [4, 4]     (production: [4096, 4096])
Wo   — matrix 4    [4, 4]     (production: [4096, 4096])
```

Each is `hidden_size × hidden_size`. With input `X0: [5, 4]`, each multiply gives `[5, 4]` — five token rows in, five rows out.

**Layers** — yes: **one layer = one block from the diagram**, run once. That block is attention, then MLP — and after each step, **the input is added back**. "32 layers" means the same block repeats **in sequence** 32 times, each pass with different weights:

```text
X0 ──► [Block 1] ──► X1 ──► [Block 2] ──► X2 ──► … ──► [Block 32] ──► X32
```

Not 32 networks side by side. The same two-step recipe (attention, then MLP), stacked 32 deep. This note uses **1 layer** so the arithmetic fits on the page.

```text
Layer  = whole block, stacked sequentially
MLP    = ordinary feed-forward neural net on each row
```

```mermaid
flowchart TB
  subgraph layers ["Layers = sequential (32 in production, 1 here)"]
    direction TB
    X0["X0 [5,4]"] --> B1["Block 1: Attention + MLP"]
    B1 --> X1["X1 [5,4]"]
    X1 --> B2["Block 2 …"]
    B2 --> X32["X32 [5,4]"]
  end
```

---

Input to the block: `X0: [5, 4]` — five token vectors from Peel 2.  
Output of the block: `X1: [5, 4]` — same shape, but each row has been updated using context from other tokens.

#### What problem does this block solve?

After embedding, `T5 cache` only knows its own row `[0.10, 0.50, 0.30, 0.40]`. It has no direct signal that the prompt mentioned `hot` or `data`. The block does two things:

```text
1. Attention  — tokens talk to each other (mix context across positions)
2. MLP          — normal neural net on each row (refine each vector on its own)
```

Both steps end with a **residual connection** — plain English: **add the input back**.

```text
output = input + change
```

Run attention (or MLP), then add that result to what went in. The block nudges the vectors; it does not throw them away. Other books say **residual** or **skip connection** — all mean the same `input + change`. You will see "residual" constantly once you read transformer papers; now you know what it is.

#### Inside the block (zoomed in)

```text
X0 [5,4]
  │
  ├─► Attention (Wq, Wk, Wv, blend, Wo) ──► + X0 (residual) ──► mid [5,4]
  │                                                                       │
  │                      MLP (W_up, zero negatives, W_down) ◄────────────┘
  │                                          │
  └────────────────────────────── + mid (residual) ──► X1 [5,4]
```

Real production diagrams often say **Add & Norm**. **Add** is the residual connection we compute here. **Norm** means normalize the row values to keep the network numerically well-behaved. This note does not hand-compute normalization; the toy numbers below focus on the attention and MLP data flow. Shapes stay `[5, 4]` throughout.

```mermaid
flowchart TB
  X0["X0 [5,4]<br/>5 token rows"]

  subgraph attn ["Attention — tokens mix (4 hidden matrices)"]
    direction TB
    X0 --> Wq["× Wq"]
    X0 --> Wk["× Wk"]
    X0 --> Wv["× Wv"]
    Wq --> Q["Q [5,4]"]
    Wk --> K["K [5,4]"]
    Wv --> V["V [5,4]"]
    Q --> SC["scores Q×Kᵀ [5,5]"]
    K --> SC
    SC --> MASK["causal mask"]
    MASK --> SM["softmax"]
    SM --> BLEND["weighted Σ V"]
    V --> BLEND
    BLEND --> WO["× Wo"]
  end

  WO --> ADD1["+ X0<br/>residual"]
  X0 --> ADD1
  ADD1 --> MID["mid [5,4]"]

  subgraph mlp ["MLP — per-token compute"]
    direction TB
    MID --> WUP["× W_up"]
    WUP --> RELU["zero negatives"]
    RELU --> WDN["× W_down"]
  end

  WDN --> ADD2["+ mid<br/>residual"]
  MID --> ADD2
  ADD2 --> X1["X1 [5,4]"]
```

---

#### Step A: Attention — the part that hides four matrices

Plain goal: for each token, decide **how much to borrow from every other allowed token**, then build a new vector as a weighted blend.

If you strip the jargon, it is: **three matrix multiplies → score grid → weighted average → one more matrix multiply.**

```text
  X0 [5,4]
    ├────× Wq ────► Q ──┐
    ├────× Wk ────► K ──┼──► Q×Kᵀ ──► [5,5] grid ──► mask ──► softmax
    └────× Wv ────► V ──┘                                      │
                                                               ▼
                                                    weighted mix of V rows
                                                               │
                                                          × Wo ▼
                                                         out [5,4]
```

**A1. Start with the actual input matrix `X0`**

`X0` is the hidden-state matrix from the embedding lookup. It has one row per token and four columns per token row.

Shape:

```text
X0: [5,4]
```

| token row | d1 | d2 | d3 | d4 |
|---|---:|---:|---:|---:|
| T1 `data` | 0.20 | 0.10 | 0.00 | 0.30 |
| T2 `flows` | 0.00 | 0.40 | 0.10 | 0.20 |
| T3 `through` | 0.30 | 0.00 | 0.50 | 0.10 |
| T4 `hot` | 0.40 | 0.20 | 0.20 | 0.00 |
| T5 `cache` | 0.10 | 0.50 | 0.30 | 0.40 |

**A2. Give the attention box real weights**

The diagram hides four learned matrices. Here are the exact values used in this note.

`Wq`, the query weight matrix:

```text
Wq: [4,4]
```

| input feature | d1 | d2 | d3 | d4 |
|---|---:|---:|---:|---:|
| d1 | 0.50 | 0.10 | -0.30 | 0.20 |
| d2 | 0.00 | 0.40 | 0.20 | -0.10 |
| d3 | 0.30 | -0.20 | 0.50 | 0.10 |
| d4 | 0.20 | 0.00 | 0.10 | 0.40 |

`Wk`, the key weight matrix:

```text
Wk: [4,4]
```

| input feature | d1 | d2 | d3 | d4 |
|---|---:|---:|---:|---:|
| d1 | 0.40 | -0.10 | 0.20 | 0.00 |
| d2 | 0.10 | 0.30 | 0.00 | 0.20 |
| d3 | -0.20 | 0.20 | 0.40 | 0.10 |
| d4 | 0.00 | 0.10 | 0.30 | 0.50 |

`Wv`, the value weight matrix:

```text
Wv: [4,4]
```

| input feature | d1 | d2 | d3 | d4 |
|---|---:|---:|---:|---:|
| d1 | 0.30 | 0.00 | 0.10 | 0.20 |
| d2 | 0.20 | 0.50 | -0.10 | 0.00 |
| d3 | 0.00 | 0.20 | 0.40 | 0.10 |
| d4 | 0.10 | -0.20 | 0.00 | 0.30 |

`Wo`, the attention output weight matrix:

```text
Wo: [4,4]
```

| input feature | d1 | d2 | d3 | d4 |
|---|---:|---:|---:|---:|
| d1 | 0.60 | -0.10 | 0.00 | 0.20 |
| d2 | 0.10 | 0.50 | 0.20 | -0.10 |
| d3 | 0.00 | 0.20 | 0.40 | 0.10 |
| d4 | 0.30 | 0.00 | -0.20 | 0.50 |

**A3. Actually multiply `X0` by `Wq`, `Wk`, and `Wv`**

```text
Q = X0 × Wq   [5,4] × [4,4] → [5,4]
K = X0 × Wk   [5,4] × [4,4] → [5,4]
V = X0 × Wv   [5,4] × [4,4] → [5,4]
```

Same input, three different weight matrices. Per token row:

| vector | role |
|---|---|
| **Q** | what am I looking for? |
| **K** | what do I advertise? |
| **V** | what info do I give if picked? |

For one concrete row, `T1 data` has input vector `[0.20, 0.10, 0.00, 0.30]`. The first query value is:

```text
Q_T1_d1 =
  0.20 * 0.50
+ 0.10 * 0.00
+ 0.00 * 0.30
+ 0.30 * 0.20
= 0.16
```

Doing all columns and all rows gives:

`Q = X0 × Wq`

| token row | d1 | d2 | d3 | d4 |
|---|---:|---:|---:|---:|
| T1 `data` | 0.1600 | 0.0600 | -0.0100 | 0.1500 |
| T2 `flows` | 0.0700 | 0.1400 | 0.1500 | 0.0500 |
| T3 `through` | 0.3200 | -0.0700 | 0.1700 | 0.1500 |
| T4 `hot` | 0.2600 | 0.0800 | 0.0200 | 0.0800 |
| T5 `cache` | 0.2200 | 0.1500 | 0.2600 | 0.1600 |

`K = X0 × Wk`

| token row | d1 | d2 | d3 | d4 |
|---|---:|---:|---:|---:|
| T1 `data` | 0.0900 | 0.0400 | 0.1300 | 0.1700 |
| T2 `flows` | 0.0200 | 0.1600 | 0.1000 | 0.1900 |
| T3 `through` | 0.0200 | 0.0800 | 0.2900 | 0.1000 |
| T4 `hot` | 0.1400 | 0.0600 | 0.1600 | 0.0600 |
| T5 `cache` | 0.0300 | 0.2400 | 0.2600 | 0.3300 |

`V = X0 × Wv`

| token row | d1 | d2 | d3 | d4 |
|---|---:|---:|---:|---:|
| T1 `data` | 0.1100 | -0.0100 | 0.0100 | 0.1300 |
| T2 `flows` | 0.1000 | 0.1800 | 0.0000 | 0.0700 |
| T3 `through` | 0.1000 | 0.0800 | 0.2300 | 0.1400 |
| T4 `hot` | 0.1600 | 0.1400 | 0.1000 | 0.1000 |
| T5 `cache` | 0.1700 | 0.2300 | 0.0800 | 0.1700 |

**A4. Score grid — who matches whom**

This step is easy to misunderstand, so separate the two jobs:

```text
Q and K decide WHERE to read from.
V is WHAT gets read.
```

`Q × Kᵀ` does **not** mix token information yet. It only creates a score table.

Think of each query row as a search request and each key row as a searchable label:

```text
T5 query: "what am I looking for?"
T4 key:   "what do I contain / advertise?"

dot product(query, key) = match score
```

A dot product multiplies matching dimensions and adds them up. If the query and key point in similar numeric directions, the score is larger. If they do not line up, the score is smaller.

Why transpose `K`? Because we want every query row to compare against every key row:

```text
Q:   [5,4]   5 query rows, each with 4 features
K:   [5,4]   5 key rows, each with 4 features
Kᵀ:  [4,5]   keys turned into columns

Q × Kᵀ: [5,4] × [4,5] → [5,5]
```

The output is a grid:

```text
row = the token doing the looking
column = the token being looked at
cell = match score between that query and that key
```

That grid is later turned into weights. Only after that do we multiply by `V` to mix actual information.

```text
scores = Q × Kᵀ / sqrt(4)
[5,4] × [4,5] → [5,5]
```

`scores[i, j]` = how strongly token `i`'s query matches token `j`'s key. We divide by `sqrt(4) = 2`, because each query/key row has width `4`; this keeps scores from getting too large before softmax.

For one concrete score, use `T5 cache` as the query row and `T4 hot` as the key column.

Symbolically:

```text
score(T5 cache looks at T4 hot)
= dot(Q_cache, K_hot) / sqrt(4)
```

Important direction:

```text
Q_cache · K_hot  = cache querying hot
Q_hot   · K_cache = hot querying cache
```

Those are different cells in the score grid.

Now substitute the actual vectors:

```text
Q_cache = [0.2200, 0.1500, 0.2600, 0.1600]
K_hot   = [0.1400, 0.0600, 0.1600, 0.0600]

score(T5 cache looks at T4 hot) =
  (0.2200 * 0.1400
+  0.1500 * 0.0600
+  0.2600 * 0.1600
+  0.1600 * 0.0600) / 2
= 0.0455
```

Doing every query/key pair gives:

| query row | T1 `data` key | T2 `flows` key | T3 `through` key | T4 `hot` key | T5 `cache` key |
|---|---:|---:|---:|---:|---:|
| T1 `data` | 0.0205 | 0.0202 | 0.0100 | 0.0167 | 0.0331 |
| T2 `flows` | 0.0200 | 0.0242 | 0.0306 | 0.0226 | 0.0456 |
| T3 `through` | 0.0368 | 0.0204 | 0.0326 | 0.0384 | 0.0433 |
| T4 `hot` | 0.0214 | 0.0176 | 0.0127 | 0.0246 | 0.0293 |
| T5 `cache` | 0.0434 | 0.0424 | 0.0539 | 0.0455 | 0.0815 |

At this point, no value vectors have moved. We only know the routing scores. The actual value mixing happens in A7.

**A5. Causal mask**

Token `T3` may not look at `T4` or `T5` (no future peeking). Masked positions get weight 0 after softmax.

```text
              T1   T2   T3   T4   T5
T1 (data)     ✓    ✗    ✗    ✗    ✗
T2 (flows)    ✓    ✓    ✗    ✗    ✗
T3 (through)  ✓    ✓    ✓    ✗    ✗
T4 (hot)      ✓    ✓    ✓    ✓    ✗
T5 (cache)    ✓    ✓    ✓    ✓    ✓
```

**A6. Softmax normalizes scores into probabilities**

For the last prompt token, `T5 cache`, nothing is masked because it may look at the full prompt.

[Softmax](https://docs.pytorch.org/docs/stable/generated/torch.nn.Softmax.html) means: take raw scores, normalize them, and convert them into probabilities that sum to `1`.

```text
softmax([0.0434, 0.0424, 0.0539, 0.0455, 0.0815])
=       [0.1980, 0.1978, 0.2001, 0.1984, 0.2057]
```

The full attention weight matrix is:

| query row | T1 `data` key | T2 `flows` key | T3 `through` key | T4 `hot` key | T5 `cache` key |
|---|---:|---:|---:|---:|---:|
| T1 `data` | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| T2 `flows` | 0.4990 | 0.5010 | 0.0000 | 0.0000 | 0.0000 |
| T3 `through` | 0.3356 | 0.3302 | 0.3342 | 0.0000 | 0.0000 |
| T4 `hot` | 0.2506 | 0.2496 | 0.2484 | 0.2514 | 0.0000 |
| T5 `cache` | 0.1980 | 0.1978 | 0.2001 | 0.1984 | 0.2057 |

These numbers are almost uniform because this toy model uses small hand-picked weights. That is intentional: it keeps the arithmetic stable on the page. A trained production model often has more structured attention patterns, where some tokens receive much larger weights than others.

**A7. Weighted average of `V` rows**

Now information actually moves.

The attention weights from A6 are the routing plan:

```text
For T5 cache:
read 19.80% from T1 data
read 19.78% from T2 flows
read 20.01% from T3 through
read 19.84% from T4 hot
read 20.57% from T5 cache
```

Say it in one sentence:

```text
I want to pay attention to this token with this probability;
if I do, what information do I get from it?
```

The attention probability answers the first half: **how much to read from that token**.

The value row answers the second half: **what information that token contributes if it is read**.

`Wv` does not decide the attention probability. `Wv` creates the payload available from each token:

```text
V_T1 = X_T1 × Wv
V_T2 = X_T2 × Wv
...
```

So for `T5 cache` reading from `T1 data`:

```text
attention_weight(T5→T1) = 0.1980
V_T1 = [0.1100, -0.0100, 0.0100, 0.1300]

contribution_from_T1_to_T5 = 0.1980 * V_T1
```

The value rows are the payloads:

```text
V_T1 = [0.1100, -0.0100, 0.0100, 0.1300]
V_T2 = [0.1000,  0.1800, 0.0000, 0.0700]
V_T3 = [0.1000,  0.0800, 0.2300, 0.1400]
V_T4 = [0.1600,  0.1400, 0.1000, 0.1000]
V_T5 = [0.1700,  0.2300, 0.0800, 0.1700]
```

So A7 means: make a new row for `T5 cache` by taking the requested fraction of each value row and adding those pieces together.

```text
blend = attention_weights × V
[5,5] × [5,4] → [5,4]
```

Symbolically:

```text
blend_T5 =
  weight(T5→T1) * V_T1
+ weight(T5→T2) * V_T2
+ weight(T5→T3) * V_T3
+ weight(T5→T4) * V_T4
+ weight(T5→T5) * V_T5
```

With numbers:

```text
blend_T5 =
  0.1980 * [0.1100, -0.0100, 0.0100, 0.1300]
+ 0.1978 * [0.1000,  0.1800, 0.0000, 0.0700]
+ 0.2001 * [0.1000,  0.0800, 0.2300, 0.1400]
+ 0.1984 * [0.1600,  0.1400, 0.1000, 0.1000]
+ 0.2057 * [0.1700,  0.2300, 0.0800, 0.1700]
= [0.1283, 0.1247, 0.0843, 0.1224]
```

That final vector is the context gathered for `T5 cache`. It is no longer just the original `cache` token. It now contains a weighted blend of payloads from all allowed previous positions.

Doing it for all rows gives:

| token row | d1 | d2 | d3 | d4 |
|---|---:|---:|---:|---:|
| T1 `data` | 0.1100 | -0.0100 | 0.0100 | 0.1300 |
| T2 `flows` | 0.1050 | 0.0852 | 0.0050 | 0.0999 |
| T3 `through` | 0.1034 | 0.0828 | 0.0802 | 0.1135 |
| T4 `hot` | 0.1176 | 0.0975 | 0.0848 | 0.1100 |
| T5 `cache` | 0.1283 | 0.1247 | 0.0843 | 0.1224 |

**A8. Output projection: multiply by `Wo`**

This is not another attention probability.

There are two different ideas with annoyingly similar names:

```text
attention weights = probabilities over token positions
model weights     = learned matrices like Wq, Wk, Wv, Wo
```

In A7, we already used the attention weights to decide how much to read from each token. That produced `blend`, the gathered context.

`Wo` is different. `Wo` is a learned output projection matrix. Its job is to take the blended context vector and remix its feature columns into the shape the rest of the transformer block expects.

What information is `Wo` adding?

Strictly speaking: none from new tokens. The token-to-token information was already gathered in A7.

What `Wo` learned during training is **how to write that gathered information back into the model's hidden-state stream**.

A useful analogy: attention gathers a message in its own working format. `Wo` translates the gathered attention result back into what the running residual stream understands.

The analogy is not "each block speaks a totally separate language." The more precise version is:

```text
attention output format  →  Wo  →  running residual-stream format
```

The residual stream is the main running representation that the residual add, normalization, multilayer perceptron, and later layers continue to operate on. `Wo` is a learned adapter into what that stream can use.

The `blend` vector is the raw result of attention:

```text
blend_T5 = [0.1283, 0.1247, 0.0843, 0.1224]
```

But the rest of the transformer does not have to use those four features exactly as-is. During training, gradient descent adjusted `Wo` to learn useful feature mixtures, such as:

```text
new d1 should use some of blend d1, some of blend d2, none of blend d3, and some of blend d4
new d2 should use a different mixture
new d3 should use a different mixture
new d4 should use a different mixture
```

In this toy model, the first output feature for `T5 cache` is:

```text
attention_out_T5_d1 =
  0.1283 * 0.60
+ 0.1247 * 0.10
+ 0.0843 * 0.00
+ 0.1224 * 0.30
= 0.1262
```

So `Wo` learned something like: when writing feature `d1` back into the residual stream, combine the gathered context features with weights `[0.60, 0.10, 0.00, 0.30]`.

In a real model, those features are not human-labeled concepts. But the role is still the same: `Wo` decides how to package the gathered attention result so the next residual add, normalization, multilayer perceptron, and later layers can use it.

In plain English:

```text
A7: gather information across tokens
A8: reshape/remix the gathered features before returning to the main hidden-state stream
```

```text
attention_out = blend × Wo
[5,4] × [4,4] → [5,4]
```

Full attention output:

| token row | d1 | d2 | d3 | d4 |
|---|---:|---:|---:|---:|
| T1 `data` | 0.1040 | -0.0140 | -0.0240 | 0.0890 |
| T2 `flows` | 0.1015 | 0.0331 | -0.0010 | 0.0629 |
| T3 `through` | 0.1044 | 0.0471 | 0.0259 | 0.0772 |
| T4 `hot` | 0.1133 | 0.0539 | 0.0314 | 0.0772 |
| T5 `cache` | 0.1262 | 0.0664 | 0.0342 | 0.0828 |

Then the residual connection adds the original input back:

```text
after_attention = X0 + attention_out
[5,4] + [5,4] → [5,4]
```

Four matrices total: `Wq`, `Wk`, `Wv`, `Wo`. The diagram shows one box, but the box hides all of this arithmetic.

---

#### Step B: MLP — more learned computation per token

After attention, each token row has gathered context from other tokens.

The MLP does not gather more tokens. Instead, it takes each already-contextualized row and runs a few more learned matrix operations on it.

Another way to say it:

```text
The MLP reads each token's own current hidden-state row.
It applies what its learned matrices know how to do to that row.
It does not look at other token rows.
```

Those learned matrices, `W_up` and `W_down`, were adjusted during training. They learned useful transformations over hidden-state features: which feature combinations to amplify, suppress, combine, or turn into new features that help next-token prediction.

Why have this step at all?

```text
Attention answers: what other token information should this row read?
MLP answers: now that this row has that context, what new features should it compute?
```

So the block has two different jobs:

```text
attention = communication across token rows
MLP       = computation inside each token row
```

The MLP is just:

```text
1. multiply by W_up     [5,4] × [4,6] → [5,6]
2. zero out negatives   [5,6] → [5,6]
3. multiply by W_down   [5,6] × [6,4] → [5,4]
```

That "zero out negatives" step is often called **ReLU**. The name sounds fancy, but in this note it only means:

```text
if value < 0, replace it with 0
if value >= 0, keep it
```

No token talks to another token here. Row `T5` only transforms row `T5`; row `T4` only transforms row `T4`; and so on. The same learned matrices are reused for every row.

```text
mid [5,4] × W_up [4,6] → [5,6] → zero negatives → × W_down [6,4] → [5,4]
X1 = mid + mlp_output
```

| stage | shape | familiar equivalent |
|---|---|---|
| `W_up` | `[5,4] → [5,6]` | first weight layer (expand) |
| zero negatives | `[5,6]` | keep positives, turn negatives into `0` |
| `W_down` | `[5,6] → [5,4]` | second weight layer (compress) |

Think: five independent tiny row processors running in parallel, one per token position.

```text
  mid [5,4]
    │
    ├── row T1 ──► [ W_up → zero negatives → W_down ] ──► out row T1
    ├── row T2 ──► [ W_up → zero negatives → W_down ] ──► out row T2
    ├── row T3 ──► [ W_up → zero negatives → W_down ] ──► out row T3
    ├── row T4 ──► [ W_up → zero negatives → W_down ] ──► out row T4
    └── row T5 ──► [ W_up → zero negatives → W_down ] ──► out row T5

  no row talks to another row — unlike attention's [5,5] grid above
```

---

#### What leaves the block

```text
BEFORE (embedding only)                    AFTER (context mixed in)

  T1 data    [0.20 · · ·]                    T1 data    [ updated row ]
  T2 flows   [ · 0.40 · ·]                    T2 flows   [ updated row ]
  T3 through [ · · 0.50 ·]        Block       T3 through [ updated row ]
  T4 hot     [ · · · 0.40]    ──────────►     T4 hot     [ updated row ]
  T5 cache   [0.10 0.50 · ·]                  T5 cache   [· · · ·]  ← saw T1–T4

  X0 [5,4]                                   X1 [5,4]
```

`T5 cache`'s row has now absorbed signal from `data`, `flows`, `through`, and `hot`. In a 32-layer model, that two-step recipe runs 32 times — attention then MLP, attention then MLP — with fresh weights each time.

---

#### One block here, many blocks in practice

That is the transformer block.

In practice, a model repeats this block many times. If there are 32 layers, the flow is:

```text
X0 → Block 1 → X1 → Block 2 → X2 → ... → Block 32 → X32
```

Each block has the same kind of structure: attention, residual add, MLP, residual add. Each block has its own learned weights.

This toy model uses **one block only**:

```text
X0 → Block 1 → X1
```

Each `X` is still a matrix with one row per token position:

```text
X1: [5,4]

row 1 = updated representation for T1 data after this block
row 2 = updated representation for T2 flows after this block
row 3 = updated representation for T3 through after this block
row 4 = updated representation for T4 hot after this block
row 5 = updated representation for T5 cache after this block
```

#### From `X1` to the next token

To predict the next token after the prompt, we use the **last token row**.

Why the last row? Because the prompt is:

```text
data flows through hot cache
```

The next token comes after `cache`, so the row for `T5 cache` is the row that represents "the prompt so far, ending at cache."

Because the model was trained on next-token prediction, this last row is special. `X1[T5 cache]` is the model's compressed representation of the sentence so far, in the form needed to predict what should come next.

It is not literally the hidden state of the next token, because the next token has not been chosen yet. But it is the hidden state that the model uses to produce the next-token distribution.

So you can think:

```text
X1[T5 cache] = "what the model currently understands about the prompt so far"
             = "the state used to predict T6"
```

In the toy model:

```text
h_last = X1[T5 cache]
h_last = [0.2738, 0.6859, 0.4420, 0.6683]
```

Treat that vector as the checkpoint after the toy block has finished attention, residual addition, and the MLP update. This README shows the attention arithmetic in detail and keeps the MLP arithmetic summarized so the main story does not restart as an appendix.

In a larger 32-layer model, the same idea would be:

```text
h_last = X32[T5 cache]
```

Now we turn that one row into a score for every token in the vocabulary:

```text
vocabulary_scores = h_last × vocabulary_projection_weight_matrix
[4] × [4,8] → [8]
```

What is `vocabulary_projection_weight_matrix`?

It is the learned final scoring table. It is trained along with the rest of the model. Each column belongs to one possible output token. Multiplying `h_last` by that table asks:

```text
how compatible is the current hidden state with each possible next token?
```

For this toy model:

```text
h_last has 4 features
vocabulary has 8 possible tokens
so the scoring table is [4,8]
```

Plain English:

```text
one final hidden vector → one score for every possible next token
```

For this toy vocabulary:

| token | `<bos>` | `data` | `flows` | `through` | `hot` | `cache` | `fast` | `.` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raw score | 0.0569 | 0.0239 | 0.1296 | 0.0332 | 0.0598 | 0.2114 | 1.3589 | -0.0588 |

These raw next-token scores are usually called [logits](https://huggingface.co/docs/transformers/en/main_classes/text_generation).

Those raw scores are not probabilities yet. Softmax normalizes them into probabilities:

| token | `<bos>` | `data` | `flows` | `through` | `hot` | `cache` | `fast` | `.` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| probability | 0.0930 | 0.0899 | 0.1000 | 0.0908 | 0.0932 | 0.1085 | 0.3418 | 0.0828 |

The largest probability is for token ID `6`, `fast`.

If we always pick the highest-probability token, the process is deterministic: same prompt, same weights, same next token. That is useful when you want repeatability, but it can make output feel rigid because the model never takes lower-probability alternatives.

In practice, many systems **sample** from the probability distribution instead of always taking the maximum. One common generation control is **temperature**: lower temperature makes the distribution sharper and more predictable; higher temperature makes it flatter, so lower-probability tokens have more chance to be picked.

A tiny intuition, not exact math:

```text
before temperature: fast 34%, cache 11%, flows 10%, others smaller
lower temperature:  fast gets even more dominant
higher temperature: fast loses some dominance; other tokens get more chances
```

So the full story is:

```text
text
→ token IDs
→ embeddings X0
→ transformer block(s)
→ final row for the last prompt token
→ vocabulary scores
→ probabilities
→ next token: fast
```

## To Generate `T7`, Do It Again

Generating `fast` gives us token `T6`.

If we want the next token after `fast`, call it `T7`, the model has to continue the same loop:

```text
current text:
data flows through hot cache fast

new input token:
T6 = fast

goal:
produce a probability distribution for T7
```

Conceptually, the model needs to:

```text
1. turn T6 fast into a hidden-state row
2. run that row through the transformer block(s)
3. let it attend backward to T1..T6
4. get the final hidden row for T6
5. project that row to vocabulary scores
6. normalize scores into probabilities
7. pick or sample T7
```

Naively, you might rerun the whole prompt every time:

```text
Generate T6: run T1 T2 T3 T4 T5
Generate T7: run T1 T2 T3 T4 T5 T6
Generate T8: run T1 T2 T3 T4 T5 T6 T7
...
```

That would be like an operating system rereading the same file blocks from disk for every `read()` call, or rebuilding a page table from scratch on every memory access. Correct, but painfully wasteful.

Inference systems are mostly about avoiding that waste.

## Why Inference Optimization Exists

Once you have seen the math, the optimization questions become natural:

```text
Which parts did we already compute?
Which parts can we keep hot in memory?
Which parts can we compute ahead of time?
Which parts can we guess speculatively and verify later?
```

Think of the transformer as a tiny operating system for a request. It has hot state, cold state, reusable state, and work that must happen on the critical path.

### Cache What Is Expensive to Recompute

During prefill, the prompt tokens `T1..T5` already produced key and value rows. Future tokens need those old keys and values to look backward.

So we cache them.

This is the key-value cache.

Careful with the overloaded word `cache`: the prompt contains the token `cache`, but the **key-value cache** is a serving-system memory structure. Same English word, different thing.

Bluntly:

```text
To generate T7, attention needs:
Q_T6
K_T1, K_T2, K_T3, K_T4, K_T5, K_T6
V_T1, V_T2, V_T3, V_T4, V_T5, V_T6
```

It does not need:

```text
Q_T1, Q_T2, Q_T3, Q_T4, Q_T5
```

Why? `Q_T6` is the current token's question. It is used once to decide what `T6 fast` should read while producing the hidden state that predicts `T7`.

`K` and `V` are different. They are how each token becomes readable memory for future tokens. `T7` will bring its own new query, `Q_T7`, but it may still need to find and read information from `T6 fast`. That is why `K_T6` and `V_T6` get stored.

That is the whole reason it is a **key-value cache**: cache the reusable memory, not old questions.

Operating system analogy:

```text
KV cache ≈ page cache / buffer cache
```

The page cache keeps recently read disk pages in memory because rereading disk is expensive. The KV cache keeps previously computed key/value tensors in memory because recomputing all prior tokens is expensive.

Without the cache, generating `T7` would redo old work for `T1..T5`. With the cache, `T6 fast` brings a fresh query and attends to stored keys/values from the past.

At this point, the model math is done. The next layer is serving: how to store and reuse those tensors efficiently when many requests are running. Two serving optimizations build directly on the key-value cache idea: [PagedAttention](https://docs.vllm.ai/en/latest/design/paged_attention/) and [RadixAttention](https://arxiv.org/abs/2312.07104).

```text
KV cache       = remember previous keys and values
PagedAttention = manage that KV memory in pages/blocks
RadixAttention = reuse KV memory when requests share token prefixes
```

PagedAttention is the virtual-memory version of KV cache management. A request's KV cache grows as tokens are generated. Different requests have different lengths, start times, and finish times. If the server tries to reserve one big contiguous chunk of GPU memory per request, memory gets wasted and fragmented.

PagedAttention says: split KV cache into fixed-size blocks, like pages. The logical token sequence can be continuous:

```text
T1 T2 T3 T4 T5 T6 ...
```

but the physical KV blocks in GPU memory do not have to be next to each other:

```text
logical KV blocks:   block 1 → block 2 → block 3
physical GPU memory: slot 9  → slot 2  → slot 14
```

That is almost exactly the page-table idea from operating systems: keep a logical view for the program, but map it to whatever physical memory blocks are available. The [PagedAttention paper](https://arxiv.org/abs/2309.06180) describes it as inspired by virtual memory and paging.

RadixAttention answers a different question: what if many requests start with the same tokens?

Example:

```text
request A: same system prompt + user question A
request B: same system prompt + user question B
request C: same system prompt + user question C
```

The KV cache for the shared system prompt is identical. Recomputing it for every request is waste.

A radix tree is a compact prefix tree: it stores shared beginnings once, then branches only where the token sequences diverge. RadixAttention uses that idea for KV cache reuse. If a new request begins with tokens the server has already processed, the server can reuse the cached KV for the longest matching prefix and compute only the missing suffix.

Operating system analogy:

```text
PagedAttention ≈ virtual memory pages for KV blocks
RadixAttention ≈ shared library pages / prefix-indexed cache reuse
```

Neither changes what attention means mathematically. They change how the serving system stores, finds, shares, and reuses the expensive KV tensors.

### Why GPU Memory Movement Dominates

There is one more hardware reason these optimizations matter so much.

A GPU is extremely fast at math when the data is already close to the compute units. NVIDIA describes modern GPUs as many streaming multiprocessors connected to a memory hierarchy with high-bandwidth DRAM and on-chip cache ([NVIDIA GPU performance background](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html)). The exact names vary by GPU, but the useful mental model is:

```text
disk / object storage
→ CPU DRAM
→ GPU HBM / global memory
→ GPU L2 cache
→ shared memory / L1 cache
→ registers
→ tensor cores / arithmetic units
```

Disk or object storage is usually part of cold model loading, not the hot token-by-token loop. During active generation, the fight is mostly about keeping weights, activations, and KV cache in GPU memory or closer.

Farther away means larger and slower. Closer means smaller and faster.

So the bottleneck is often not "can the GPU multiply fast enough?" It is "can we feed the GPU fast enough without drowning in data movement?"

This is why many inference optimizations are really about one goal:

```text
do more useful math per byte moved
```

That idea is often called **arithmetic intensity**: how many operations you get for each byte of data moved. NVIDIA's matrix multiplication performance guide discusses this idea for deep learning operations ([NVIDIA matrix multiplication performance guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)).

For example, suppose a GPU kernel loads some hidden-state values from GPU memory. If it does one operation, writes the result back, then another kernel loads the same data again for the next operation, that extra load and write are expensive.

Better:

```text
load data once
do operation A
do operation B while the data is still in registers or on-chip memory
write the final result back once
```

That is the motivation behind many kernel-level optimizations:

```text
operator fusion  = combine adjacent operations to avoid extra reads/writes
tiling           = move a block of data close to compute and reuse it many times
quantization     = move fewer bytes for the same conceptual tensor
batching         = make one weight load serve more tokens or requests
KV caching       = avoid recomputing and reloading old attention memory
PagedAttention   = avoid wasting and copying KV memory
RadixAttention   = avoid recomputing shared-prefix KV memory
```

The big theme:

```text
Compute is fast.
Movement is expensive.
Use every byte you moved before sending it back.
```

### Split Cold Start From Hot Loop

The first pass over the prompt is called **prefill**.

Prefill is like process startup:

```text
load program pages
initialize memory
populate caches
do the expensive setup
```

For an inference request:

```text
prefill = process the whole prompt and fill the KV cache
```

After that comes **decode**, the hot loop:

```text
decode = process one new token at a time using the cache
```

Operating system analogy:

```text
prefill ≈ cold start / loading working set
decode  ≈ hot loop over an already-warmed working set
```

The two phases have different bottlenecks. Prefill is large parallel work over the prompt. Decode is latency-sensitive repeated work, one token after another.

### Do Work Ahead of Time When You Can

If many requests share the same prefix, the prefix can sometimes be processed once and reused.

Example:

```text
shared system prompt
+ user-specific question
```

The shared system prompt is like shared library pages in an operating system. The OS does not want every process to load identical code pages independently if they can be shared. In inference, prefix caching asks a similar question:

```text
Have I already processed this prefix?
Can I reuse its cached state?
```

Not every workload allows this, but when it does, it moves work off the critical path.

### Speculate, Then Verify

Speculative decoding is the branch prediction idea.

An operating system and CPU do not always wait politely for certainty. CPUs guess which branch will run, execute ahead, and keep the work if the guess was right. If the guess was wrong, they throw it away and recover.

Inference can do a similar trick:

```text
small fast draft model guesses several next tokens
large model verifies those guesses
accepted guesses are kept
wrong guesses are discarded
```

The goal is not to change the model's answer. The goal is to get more accepted tokens per expensive pass of the large model.

Operating system analogy:

```text
speculative decoding ≈ branch prediction / speculative execution
```

Good guesses make the pipeline feel much faster. Bad guesses get rolled back.

### Keep the Working Set Close

The model weights, KV cache, and current token state are the working set of the request.

If the working set is too large, too fragmented, or constantly moved between memory levels, latency suffers. That is the same old systems story:

```text
cache locality matters
memory bandwidth matters
batching changes throughput and latency
scheduling decides who waits
```

LLM inference looks exotic, but the optimization instincts are familiar:

```text
avoid recomputing old work
keep hot data close
separate setup from the hot loop
share common prefixes
speculate when verification is cheaper than waiting
batch carefully
```

The math above tells us what the machine is doing. The systems work is deciding which parts of that math must happen now, which parts can be reused, and which parts can be guessed safely enough to make the request faster.
