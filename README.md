# llm — a toy LLM in pure Go

A complete, working transformer language model in Go with **zero external
dependencies**. Standard library only: no cgo, no BLAS, no ML framework.
Tokenizer, tensors, autodiff, attention, optimiser and sampling are all written
from scratch.

The goal is not a competitive model. It is a system small enough to hold in your
head and fast enough that changing one piece and measuring the effect takes
minutes, so that questions like "does a bigger BPE vocabulary actually help?"
can be answered by experiment rather than by argument.

```
go build ./... && go test ./...
```

The zero-dependency claim is checkable, not aspirational:

```
go list -deps -f '{{if not .Standard}}{{.ImportPath}}{{end}}' ./...
```

Every line of output must be one of our own `github.com/exploded/llm/...`
packages. Anything else is a third-party dependency that has crept in.

(An empty `go mod graph` is *not* the right check — modern Go emits `go` and
`toolchain` version edges there even for a module with no requires at all, so
that test fails on a perfectly clean project.)

## Status

| Milestone | State |
|---|---|
| M1 Foundations — RNG, tensors, matmul ladder | done |
| M2 Autograd — tape, ops, gradcheck | done |
| M3 Tokenizers + data | done |
| M4 Model + training | done |
| M5 Dashboard + KV cache + playground | done |
| M6 Experiments — tokenizer study | done |
| M7 Chat (base → instruct) | done |

## Try it

```bash
go run ./cmd/serve        # then open http://localhost:8080
```

On Windows, `serve.bat` does the same and opens the browser once the port is
actually listening. `set PORT=9000` moves it off 8080.

That is the whole interface. There is one command, it takes no flags worth
remembering, and everything the project does happens in the browser:

| Page | What it does |
|---|---|
| **Training** | live metrics and a server-rendered SVG loss curve |
| **New run** | corpus, tokenizer, model shape and schedule, with Start and Stop |
| **Corpora** | download or generate corpora; ticks show what is ready to train on |
| **Checkpoints** | save, load, evaluate and delete trained models |
| **Tokenizer** | segment text with every tokenizer side by side, and benchmark them |
| **Study** | one model per tokenizer under matched compute, ranked by bits/byte |
| **Playground** | streaming generation with temperature, top-k, top-p, repeat penalty |
| **Chat** | fine-tune a base model into a chat model, then talk to it |
| **Guide** | every explanation in the UI, in reading order |

Every number, control and label carries a `?` explaining what it is and whether
it is worth watching — hover it, tap it, or tab to it. Live updates pause while
one is open so an explanation cannot vanish mid-sentence. The Guide page collects
all of them; both are generated from one registry in `internal/web/help.go`, so a
tooltip and the guide cannot disagree.

Starting a run replaces the model in memory and clears the chart: the dashboard
shows a single run at a time, because a chart mixing two sets of settings
misleads about what caused what. Training, fine-tuning and the tokenizer study
share one job slot for the same reason — they all want the same CPU, and running
two would produce two half-speed runs reporting into one chart.

### The defaults, and why

The New run page opens on **BPE at 1024 merges, learning rate 1e-3**. Both were
measured on Shakespeare at the default shape, 250 steps, holding *steps* constant
because that is what the form asks for:

| tokenizer | LR | val loss | **bits/byte** | time |
|---|---|---|---|---|
| char | 3e-4 | 2.5459 | 3.6729 | 2m52s |
| char | 1e-3 | 2.4503 | 3.5350 | 2m50s |
| bpe | 3e-4 | 5.4523 | 3.1202 | 3m22s |
| **bpe** | **1e-3** | 4.9464 | **2.8307** | 3m21s |

A 23% better model for 18% more wall clock, and the two changes compound. The
ordering agrees with the M6 study below, which held *tokens* constant instead, so
it is not an artefact of the comparison.

Note that val loss ranks these exactly backwards — char scores about twice as
well on it while being the worse model. That is the trap the M6 section documents
at length, and it is visible here in the defaults themselves.

Char is one dropdown away and remains the right choice for checking against
published char-level results, which exist for this corpus and no other.

### Why there is no CLI

There used to be seven commands — `corpus`, `tok`, `train`, `gen`, `eval`, `sft`,
`study` — each with its own flags and its own way of assembling the same objects.
They are gone. The assembly lives in `internal/runner`, `internal/sft` and
`internal/study`, and the dashboard drives it.

The one survivor is `cmd/profile`, which writes pprof files for `go tool pprof`
to read. Its output is an input to another command-line tool, so a page could
only ever have replaced half of it.

## M4 results — trained on Shakespeare

New run page: corpus `shakespeare`, tokenizer `char`, 4000 steps, batch 24,
learning rate 1.2e-3.

**817k parameters, 47 minutes, ~4,500 tokens/second.** Final held-out figures:

| metric | value |
|---|---|
| val loss | **1.6407** nats/token |
| bits per byte | **2.3670** |
| perplexity | 5.2 |
| loss at init | 4.19 = ln(66) ✓ |

Sample after training (temperature 0.8, top-k 40):

```
First that poise of his deadfered in our shall
A before in should have be to is all-sain
Which of any ance and far this grace ends,
And the king to the king his pardon,
From of I am the shall show my brother but marcheds with thee,
That thou speak.

PRINCE EDWARD:
What, may we it with all a gracious did.

KING HENRY VI:
No, the countent prove and but show, whose many works:
And with with thy lords
```

Real character names, correct verse layout, mostly real English words, plausible
Shakespearean cadence — from a model with fewer parameters than a small JPEG, on a
CPU, in under an hour.

### About the 1.45–1.50 target

The plan set that as a correctness gate, citing published char-level Shakespeare
results. **That number is not a like-for-like comparison and should not be read as
one.** The commonly quoted ~1.47 comes from a nanoGPT configuration with 6 layers,
384 embedding, 256 context — about **10.6M parameters, 13× this model**. Our 817k
model reaching 1.64 is a reasonable place for its size, not a shortfall against a
gate it was ever going to clear.

Stated honestly: the gate as written was calibrated for a different model, and
comparing against it directly would have been misleading in our favour or against
it depending on which way it landed. The measured number is 1.6407; the reference
is 1.47 at 13× the parameters. Scaling this model up is the way to test the gate
properly, and 6 layers / 384 width / 256 context is the run to do it with.

## M6 results — the tokenizer study

The experiment the project was built for. One model trained per tokenizer, every
variant seeing **exactly the same 1M tokens** (not the same epochs), then compared:

Study page, 1M tokens per variant.

| tokenizer | vocab | bytes/tok | val loss | **BITS/BYTE** | params |
|---|---|---|---|---|---|
| char | 66 | 1.00 | **2.3498** ← *best* | 3.3901 ← *worst* | 817k |
| byte | 256 | 1.00 | 2.3484 | 3.3880 | 841k |
| bpe-256 | 512 | 2.01 | 3.7879 | 2.7937 | 874k |
| bpe-512 | 768 | 2.36 | 4.1547 | 2.6844 | 907k |
| bpe-1024 | 1280 | 2.77 | 4.5885 | 2.6259 | 972k |
| **bpe-2048** | 2304 | 3.22 | **5.0101** ← *worst* | **2.5558** ← *best* | 1.10M |
| bpe-1024-nopretok | 1280 | 2.66 | 4.7867 | 2.8078 | 972k |

### The two rankings are exactly inverted

This is the trap, measured. Rank by **val loss** and char-level wins by a huge
margin — 2.35 against bpe-2048's 5.01, more than twice as good. Rank by **bits per
byte** and that ordering reverses completely: bpe-2048 is best and char is worst.

Per-token loss is not wrong, it is answering a different question. A bpe-2048 token
carries 3.22 bytes, so each prediction is genuinely harder; 5.01 nats to predict
3.22 bytes is better value than 2.35 nats to predict one. Dividing by source bytes
removes the tokenizer from the denominator and the comparison becomes valid.

Anyone reading the loss column alone would confidently pick the worst tokenizer in
the table.

### The generated samples settle it independently

Loss numbers are abstract, so it is worth seeing what these models actually
produce. Same compute, same step count:

```
char       "The the the the the the the the the the the the the thean t..."
bpe-1024   "DUKE VINCENTIO: / I'll be not not. / KING RICHARD III: ..."
bpe-2048   "KING RICHARD II: / I'll be the king. / KING RICHARD II: ..."
```

The char model — the one with by far the best per-token loss — has learned to emit
the single most common word forever. The BPE models have learned speaker labels,
dialogue structure and grammatical clauses. **Bits per byte and the samples agree;
val loss is the odd one out.** Three independent signals, and the misleading metric
is the one people usually quote.

(All models are undertrained at 488 steps, which is why even the good samples loop.
The comparison is still valid because compute is matched — but the absolute numbers
are far from the 2.37 bits/byte the 4000-step run reached.)

### Pre-tokenization, measured on model quality

At 1024 merges: **2.6259 bits/byte with pre-tokenization, 2.8078 without** — a 6.9%
gain, on top of the 40× faster training and 60–200× faster encoding from M3. The
sample confirms it: the non-pre-tokenized model produced `"PLUS: / Some to hort the
senie: this / To purie: this"`, which has lost the speaker-label structure the
others learned.

### What this study does not control for

**Parameter count.** A larger vocabulary means a larger embedding table, so
bpe-2048 carries 1.10M parameters against char's 817k — 35% more. Some of its
advantage is plausibly just capacity rather than better tokenization. Separating the
two means re-running with the embedding width adjusted so the totals match, and the
study page prints this caveat itself rather than leaving the reader to notice.

**One anomaly:** bpe-512 generated an empty sample. Not investigated; the loss and
bits-per-byte figures for that row are consistent with its neighbours, so it looks
like a generation-time quirk rather than a training failure, but it is unexplained.

## M6 results — where the time actually goes

```
go run ./cmd/profile -vocab 66 -cpuprofile runs/cpu.prof
go tool pprof -top runs/cpu.prof
```

Phase breakdown at the default config (16×128 tokens/step):

| phase | time | share |
|---|---|---|
| forward | 211.7ms | 46.1% |
| backward | 246.2ms | 53.7% |
| optimiser | 1.0ms | 0.2% |
| **step** | **459.0ms** | 4,462 tok/s, ~21.9 GFLOP/s effective |

### The profile refuted my hypothesis, which is why it was worth running

Seeing forward take 46% — well above the third that a matmul-only model predicts —
the obvious explanation was overhead in the surrounding code: `Reshape` performs a
`Clone()`, attention does four `SwapAxes` copies per block, and GELU calls
`math.Tanh` in float64. All plausible, all wrong.

```
  30.29%  tensor.kernelTN
  30.24%  tensor.kernelNT
  28.08%  tensor.kernelNN     <- 88.6% in three matmul kernels
   1.30%  math.tanh
   1.02%  tensor.SwapAxesInto
   0.88%  runtime.memclrNoHeapPointers
   0.62%  runtime.memmove
```

**88.6% of training time is in the three matmul kernels.** The suspected culprits
together account for under 4%: the axis-swap copies are 1.0%, all memory movement
is 1.5%, and every transcendental function combined is about 2%.

Two things follow. First, the M1 optimisation ladder was aimed at exactly the right
target, and the ~20× it bought applies to nearly all of training time. Second,
further speedup has to come from the matmul kernels themselves — hand-written SIMD
assembly, or a GPU backend — or from performing fewer of them. Micro-optimising
`Reshape` to avoid its copy would buy well under 1%, and it was the first thing that
looked worth doing.

`kernelTN` is the clearest signal in the table: it runs *only* in the backward pass,
computing weight gradients, and it alone is 30% of total runtime. That is the
kernel the M1 register-blocking work took from 24 to 39 GFLOP/s.

### Not done

The plan also lists **fused attention** and **RoPE versus learned positional
embeddings** as M6 experiments. Neither was started. The architecture supports
swapping the positional scheme (`Config.PosEnc`) and attention is composed from
primitives that a fused kernel could replace, but the experiments themselves remain
open.

## M4/M5 results — the model

Default config: 4 layers, 4 heads, 128 embedding, 128 context. **817k parameters**
char-level on Shakespeare (972k with a 1280-token BPE vocabulary). Trains at about
**4,500 tokens/second** on the 3700X.

Three architectural tests earn their place:

**`TestLossAtInitialisation`** — an untrained model should be maximally uncertain,
so its first loss must be ln(vocabSize). Measured: 3.55 vs ln(32)=3.47, 5.53 vs
ln(256)=5.55, 8.32 vs ln(4096)=8.32. One forward pass tells you the initialisation
scale is right; the alternative is staring at a loss curve wondering why it
plateaus.

**`TestCausalityNoFutureLeak`** — changing a token must not alter predictions at
*any* earlier position. This is the most important test in the model package. A
model that can see the future drives training loss towards zero and looks like
spectacular success right up until you sample from it. Shape checks cannot catch a
mask applied to the wrong axis; this does.

**`TestOverfitTinyBatch`** — 2×16 tokens memorised to loss **1e-6**. This rules
out, in one run, essentially every bug in the gradient, optimiser, loss and data
plumbing. Failing it means no amount of hyperparameter tuning on the real corpus
will help.

### The KV cache is a second forward pass, so it is pinned to the first

Generation without a cache re-runs the model over every preceding token, making
cost per token linear and a full context O(N²). The cache stores each position's
keys and values once — valid precisely because a causal model's key at position *i*
never depends on anything after *i*.

The cost is that `kvcache.go` is a **second implementation of the forward pass**,
bypassing the autograd tape and computing attention with plain loops. Two
implementations drift unless something holds them together, and a cache that
silently diverges poisons every generation while the model looks fine.
`TestKVCacheMatchesUncached` and `TestCachedAndUncachedGenerationAgree` are what
hold them together — the latter compares *generated text* under greedy decoding, so
any logit disagreement large enough to flip an argmax shows up as different output.

One honest limitation: the model uses **absolute** learned positional embeddings,
so when generation runs past the context window every remaining token shifts
position and its cached key becomes invalid. There is no cheap fix; the cache
rebuilds at that boundary. Rotary embeddings would avoid it, which is a good
argument for trying them.

## M7 results — base model to chat model

The Chat page runs both stages and scores the result. Measured on a 335k
parameter model, 3 layers, 96 embd, trained in about five minutes:

**Before fine-tuning**, asked *"what colour is the cat?"*:

```
it is blue. what size is the fox? it is small. what does the...
```

It continues the text, generating both sides of the conversation — because that is
what its training data looks like. This is a base language model behaving exactly
as it should.

**After supervised fine-tuning**, same question:

```
the cat is grey.
```

It answers, and it stops.

**Held-out accuracy: 40/40 = 100%** on every fact in the closed world, using
greedy decoding. The domain is deliberately narrow (eight animals, five attributes
each) precisely so that "did it work?" has a definite answer rather than a
judgement about whether output looks conversational.

Three things produce that transformation, and all three are separately testable:

| Component | What it does | Test |
|---|---|---|
| Chat template | renders turns with reserved `<\|user\|>` / `<\|assistant\|>` / `<\|end\|>` markers | `TestSpecialTokensAreAtomic` |
| Loss masking | scores assistant spans only — **46.9%** of positions here | `TestMaskCoversExactlyAssistantSpans` |
| EOS handling | generation halts at `<\|end\|>` instead of inventing the next question | `TestGenerateStopsAtStopToken` |

The mask coverage is printed during fine-tuning rather than assumed. Near 100%
would mean the mask is not applied and the model is being trained to write the
user's messages too; near 0% would mean it is inverted. Roughly half is what
balanced dialogue should give, and it is the kind of error that never shows up in
a loss curve.

## M1 results

### The matmul optimisation ladder

Five implementations of the identical computation `C = A@B`. The FLOP count is
the same in every rung — only the memory access order changes. Measured at
256×256×256 on an 8-core/16-thread Ryzen 7 3700X:

| Rung | Idea | GFLOP/s | vs naive |
|---|---|---|---|
| 1. naive | textbook `i,j,k` triple loop | 1.8 | 1.0× |
| 2. reordered | swap inner loops to `i,p,j` | 3.3 | 1.8× |
| 3. tiled | 64³ cache blocking | 4.9 | 2.7× |
| 4. parallel | goroutines over output rows | 28.6 | 15.6× |
| 5. blocked | 4 output rows at once | 36.7 | **20×** |

At the shape the model actually uses (4096×512×128, a Linear layer at the
default config) rung 5 reaches **42 GFLOP/s**, and 45 GFLOP/s at 512³.

Two findings worth recording, both of which contradicted the initial guess:

**Go gets much further than expected.** The first estimate was single-digit
GFLOP/s, on the reasoning that Go will not emit AVX from portable code. That is
still true — this is scalar SSE — but ~1.4 FLOP/cycle/core well-pipelined across
8 cores lands at 45 GFLOP/s. Hand-written assembly is a legitimate later rung,
but it is chasing a smaller multiple than it first appeared.

**Arithmetic intensity beats contiguity.** The transposed kernel `NT` has both
dot-product operands contiguous, so it looked like it should be the fastest of
the four transposition cases. Measured, it was half the speed of the
untransposed `NN` — because `NN` used 4-row register blocking and `NT` did not.
Applying the same blocking to `NT` and `TN` nearly doubled them:

| Case | Used by | Before | After |
|---|---|---|---|
| `NN`  C = A@B    | forward | 41.3 | **47.1** |
| `NT`  C = A@Bᵀ   | forward (weights as `[out,in]`), backward `dA` | 22.3 | **42.6** |
| `TN`  C = Aᵀ@B   | backward `dB` | 24.2 | **38.9** |
| `TT`  C = Aᵀ@Bᵀ  | unused | 4.3 | 6.1 |

Once the access pattern is already sequential, the binding constraint is how
much arithmetic happens per byte loaded — not whether the loads are contiguous.

**Parallel scaling** (rung 5, 4096×512×128):

| Workers | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| GFLOP/s | 5.1 | 9.1 | 13.6 | 25.7 | 43.4 |

8.5× from 1→16 on 8 physical cores. Close enough to linear to conclude the
kernel is *not* memory-bandwidth starved at these sizes — a bandwidth-bound
kernel's curve flattens early, and this one does not.

Reproduce all of the above:

```
go test -run=XXX -bench=Ladder           ./internal/tensor
go test -run=XXX -bench=MatMulFlags      ./internal/tensor
go test -run=XXX -bench=MatMulScaling    ./internal/tensor
```

## M2 results

125 tests pass. Every op is gradient-checked against finite differences, and the
engine trains end to end:

| End-to-end check | Result |
|---|---|
| Fit `y = x²` with an MLP | MSE 0.674 → 0.000312, **2158× reduction** (RMS error 1.8% of range) |
| XOR classification | **4/4 correct**, loss → 0.00013 |
| Overfit a 12-token sequence | **12/12 tokens**, loss 2.30 → 0.00054 |
| Loss at init ≈ ln(vocab) | 2.30 vs ln(7)=1.95 ✓ |
| Determinism | two runs, **bit-identical** loss curves |
| Backend seam is live | ops verified to route through `tensor.Default` |

### The tape

Tensor-level, not scalar-level: a micrograd-style node-per-element engine would
allocate tens of millions of nodes per forward pass. One node per *operation*
means a few hundred per step, with the arithmetic staying inside the blocked
parallel kernels.

**No topological sort is needed.** Operations are appended in execution order, and
an op cannot execute before its inputs exist — so the tape is already in
topological order and walking it backwards is exactly a reverse topological order.
Not a shortcut with caveats; exact, and it removes a category of graph-traversal
bugs entirely.

### Two things gradcheck taught us

**1. float32 imposes a hard resolution floor, and it must be designed around.**
The first tolerance model (pure relative error, 1e-3) produced failures across
half the ops. They were not bugs. A loss of magnitude *L* is representable only to
*L·ε*, so the measured difference `L(x+h) − L(x−h)` carries that much absolute
error, and dividing by 2h leaves a noise floor of `L·ε/2h` on the numeric
gradient — about **1e-5** for our losses at h=5e-3. Gradient components below that
cannot be verified at all; push h smaller and the loss difference underflows to
exactly zero.

Rather than assume, `TestFiniteDifferenceNoiseScaling` settles it empirically:
cancellation noise scales as 1/h, a real backward bug does not. Measured, the
error fell **187× for a 500× increase in h** — clean 1/h behaviour. The tolerance
is now an `allclose` test with a computed noise floor, and
`TestFloat32LossQuantisation` prints the measured limit so it stays visible.

**2. Reducing with `Sum` cannot catch a transposed gradient.** A plain sum gives
every output an upstream gradient of exactly 1, and an all-ones vector is
invariant under permutation and transposition — so a backward pass that transposed
or head-permuted its result produces identical gradients and passes. Since that is
among the most common attention bugs, gradcheck reduces via a **random
projection** instead. `TestGradCheckDetectsTransposedGradient` confirms both
halves: the projection catches it, and `Sum` demonstrably does not.

Both meta-tests matter because a gradcheck that silently always passed would make
every other test in the suite worthless.

## M3 results — the tokenizer comparison

Corpora page: download `shakespeare`. Tokenizer page: benchmark against it with
merge counts 256, 1024, 4096.

Measured on TinyShakespeare (980 KB train, 109 KB held out):

| tokenizer | vocab | tokens | bytes/tok | train | unk% | enc MB/s | exact |
|---|---|---|---|---|---|---|---|
| byte | 256 | 111538 | 1.00 | – | 0.00 | 120.4 | yes |
| char | 66 | 111538 | 1.00 | 7ms | 0.00 | 62.0 | yes |
| word | 4097 | 25810 | 4.32 | 24ms | **11.10** | 75.2 | **NO** |
| bpe-256 | 512 | 58216 | 1.92 | 4.6s | 0.00 | 0.4 | yes |
| bpe-256-pretok | 512 | 57014 | 1.96 | **114ms** | 0.00 | **23.6** | yes |
| bpe-1024 | 1280 | 45343 | 2.46 | 6.0s | 0.00 | 0.1 | yes |
| bpe-1024-pretok | 1280 | 44238 | 2.52 | **137ms** | 0.00 | **21.9** | yes |
| bpe-4096 | 4352 | 33603 | **3.32** | 7.6s | 0.00 | 0.0 | yes |
| bpe-4096-pretok | 4352 | 34683 | 3.22 | **170ms** | 0.00 | **22.9** | yes |

### The finding: pre-tokenization is not mainly a linguistic choice

It was included as a knob about whether merges should cross word boundaries. That
turns out to be the *smaller* effect. Pre-tokenization makes BPE **40–45× faster to
train** (7.6s → 170ms) and **60–200× faster to encode** (0.1 → 21.9 MB/s), for
essentially identical compression.

The reason is algorithmic. Encoding applies merges by repeatedly scanning a piece
for the lowest-rank applicable pair, which is quadratic in piece length. With
pre-tokenization a piece is a word — about five characters. Without it, a piece is
an entire line, and the quadratic term bites hard. Encoding 1 MB at 0.1 MB/s takes
ten seconds, which would dominate every experiment we want to run.

So the honest summary is: pre-tokenization is what makes BPE *tractable*, and the
question of whether cross-word merges help is a second-order effect on top.

And that second-order effect is real but small, with a visible crossover: at 256
and 1024 merges pre-tokenization compresses slightly **better**, while at 4096
merges plain BPE wins (3.32 vs 3.22 bytes/token) — with enough vocabulary, tokens
spanning `" the"`-style boundaries do start paying off. On this corpus, 16 of 69
learned tokens contain an interior space when pre-tokenization is off.

### The other finding: word-level fails visibly

11.1% of held-out tokens are unknown, and `exact = NO`. That is information
destroyed at encode time, placing a floor on achievable loss that no amount of
training can lower — and it is why word-level's excellent 4.32 bytes/token is not
the bargain it appears to be. On a smaller vocabulary it gets much worse: with 16
words, 88.9% of held-out tokens are unknown.

### Reading the table correctly

The table deliberately does **not** claim which tokenizer produces the best model.
Compression is necessary but not sufficient — a tokenizer can compress well and
still be hard to predict. Answering that needs a training run per tokenizer,
compared by **bits per byte**, never by per-token loss. `internal/metrics`
documents the trap in full; `TestBitsPerByteIsTokenizerIndependent` demonstrates
two models with a 4× per-token loss difference that are in fact exactly equally
good.

## Project structure

```
cmd/
  serve/    the dashboard; the only way in
  profile/  where training time actually goes (writes pprof for go tool pprof)
internal/
  rng/        deterministic xoshiro256**, checked against a published vector
  tensor/     Tensor, matmul ladder, kernels, the Backend seam
  autograd/   tape, ops, gradcheck
  nn/         Linear, norms, attention, MLP, Block, GPT
  optim/      AdamW, gradient clipping, LR schedule
  tokenizer/  byte, char, word, BPE + pre-tokenization
  data/       corpora, synthetic tasks with ground truth, batching
  metrics/    bits per byte, perplexity, accuracy, loss accumulation
  sample/     temperature, top-k, top-p, repeat penalty
  ckpt/       atomic checkpoint save and load, plus the on-disk store
  corpus/     fetch, generate and catalogue corpora; the manifest
  train/      training loop, generation, KV cache, profiling
  chat/       chat template, loss masking, synthetic dialogue
  eval/       held-out bits per byte for a saved checkpoint
  sft/        base model -> chat model, both stages
  study/      the tokenizer experiment under matched compute
  runner/     run spec -> built model; the one path every caller shares
  web/        the dashboard: every page, and the job and task machinery
```

## Design notes

**Row-major, flat `[]float32`, no strided views.** Strides would make transpose
free but force every kernel to carry an index-arithmetic slow path that silently
defeats the fast path. We copy on transpose and keep all kernels on contiguous
memory. Where transposition is needed in the hot path it is *fused into the
matmul* instead of materialised — see the `MatMulFlags` cases above.

**float32 data, float64 accumulation.** Parameters and activations are float32
to halve memory traffic. Sums — losses, norms, softmax denominators — accumulate
in float64. `TestSumUsesFloat64Accumulation` demonstrates why with a case where
naive float32 summation is off by 5%: once the running total passes 2²⁴ the
increments round away entirely.

**Shape errors panic.** A shape mismatch is always a bug, never a recoverable
condition, and threading `error` through every op would obscure the model code.

**A `Backend` seam with one implementation.** All kernels sit behind
`tensor.Backend`, currently only `CPU`. Nothing in autograd, nn or optim names a
backend. The seam is cheap now and makes a future GPU backend an addition rather
than a rewrite; see the plan's GPU section for why that is deferred.

## Testing notes

Correctness rests on a few deliberate choices:

- **An independent float64 reference.** Every matmul rung is diffed against a
  deliberately naive implementation whose only job is to be trustworthy.
- **Awkward shapes.** Sizes are prime and off-tile (`7×13×11`, `65×67×63`)
  because remainder paths are where off-by-one bugs live. A round-numbers test
  suite passes on broken remainder handling.
- **Sentinel prefill.** Output buffers are filled with `-12345` first, so a
  kernel that fails to write part of its output is caught rather than passing
  because the buffer happened to already be zero.
- **Every worker count.** Kernels are checked at 1, 2, 3, 7, 16, 64 and 256
  workers, since parallel bugs hide in uneven splits.
- **Reference vectors, not self-goldens.** The RNG is checked against published
  xoshiro256\*\* output for state `{1,2,3,4}`, which proves we implemented the
  real algorithm rather than locking in whatever we happened to write.

**`go test -race` cannot run in this environment** — the race detector requires
cgo, and no C compiler is installed. The kernels' safety instead rests on
`TestParallelPartitionsExactly`, which verifies chunk ranges cover `[0,n)` with
no gaps or overlaps at every worker count, and on the invariant that each
goroutine writes only within its own row range. That is a sound argument but not
equivalent to the detector; installing a C toolchain and running `-race` once is
worthwhile.
