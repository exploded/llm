package web

import (
	"fmt"
	"html/template"
	"strings"
)

// Every explanation in the UI lives here, in one list, rather than being scattered
// through templates and handler fragments.
//
// Two reasons. The dashboard renders in three different ways — Go string fragments
// pushed over SSE, html/template pages, and inline SVG — and an explanation that
// had to be written in each of those places would drift between them. And a single
// list can be rendered in full: the Guide page is generated from this slice, so
// everything explained on hover is also readable in one sitting, which is what
// makes the difference between tooltips and a place to learn.
//
// Order is significant: it is the order the Guide page presents them in, so the
// entries within a group read as a sequence rather than a glossary.
type helpEntry struct {
	Key   string
	Group string
	Title string
	// Body may contain simple inline markup (<b>, <em>, <code>). It is authored
	// here, never user input, so it is emitted unescaped.
	Body string
}

var helpEntries = []helpEntry{
	// -----------------------------------------------------------------------
	{
		Key: "params", Group: "This run", Title: "Parameters",
		Body: `Every number the model learns — all the weights and biases, counted together. ` +
			`Nothing else about the model is learned; training is entirely the act of moving these numbers. ` +
			`For scale: this model has a few hundred thousand, GPT-3 had 175 billion. The architecture here ` +
			`is the same one, differing only in size and training data.`,
	},
	{
		Key: "tokenizer", Group: "This run", Title: "Tokenizer",
		Body: `A neural network cannot read text, only numbers. The tokenizer is the fixed rule that ` +
			`converts a string into a list of integer ids and back again. It is chosen before training and ` +
			`can never change afterwards: the model learns what id 42 means, so a different tokenizer would ` +
			`make every weight meaningless.<br><br>` +
			`This run uses the one named here. <b>BPE</b> is the default: it merges frequent character pairs ` +
			`into subword tokens, which on this corpus is worth roughly 23% in bits per byte against ` +
			`<code>char</code> at the same number of steps. <code>char</code> means one token per character ` +
			`and remains the right choice for comparing against published char-level results.<br><br>` +
			`Beware that per-token loss ranks these <em>backwards</em> — char scores about twice as well on ` +
			`it while being the worse model — because a BPE token carries more information, so predicting ` +
			`one is a harder problem. Compare by bits per byte. The <b>Tokenizer</b> page shows all four ` +
			`splitting the same text side by side, and the <b>Study</b> page measures them properly.`,
	},
	{
		Key: "vocab", Group: "This run", Title: "Vocabulary size",
		Body: `How many distinct token ids exist. It sets the width of the model's output layer: at every ` +
			`position the model produces exactly this many scores, one per possible next token.<br><br>` +
			`A character tokenizer on Shakespeare gives roughly 65 — the distinct letters, digits and ` +
			`punctuation in the text. BPE gives whatever merge count you asked for. Bigger vocabularies mean ` +
			`fewer tokens per sentence but a larger, slower output layer.`,
	},
	{
		Key: "corpus", Group: "This run", Title: "Corpus",
		Body: `The training text, and its size on disk. It is split into a training portion and a held-out ` +
			`validation portion the model never trains on — which is the only reason validation loss means ` +
			`anything.<br><br>` +
			`The corpus is the entire world the model knows. Everything it can say, it learned here.`,
	},

	// -----------------------------------------------------------------------
	{
		Key: "step", Group: "Training metrics", Title: "Step",
		Body: `One optimiser update: take a batch of text, predict the next token at every position, measure ` +
			`how wrong that was, and nudge every parameter a little in the direction that would have been ` +
			`less wrong. Training is this, repeated.<br><br>` +
			`Set with <code>-steps</code>.`,
	},
	{
		Key: "train-loss", Group: "Training metrics", Title: "Training loss",
		Body: `Cross-entropy on the batch just trained on, in nats per token. Concretely: the negative log of ` +
			`the probability the model assigned to the token that actually came next, averaged over the batch.<br><br>` +
			`A loss of 0 means perfect prediction. A loss of <code>ln(vocab)</code> — about 4.2 for a 65-token ` +
			`vocabulary — means the model is guessing uniformly, which is where it starts.`,
	},
	{
		Key: "val-loss", Group: "Training metrics", Title: "Validation loss",
		Body: `The same measurement, on text held out from training. This is the honest number.<br><br>` +
			`Training loss can always be driven down by memorising. Validation loss only falls if the model ` +
			`has learned something that transfers. When training loss keeps dropping and validation loss ` +
			`starts rising, the model has begun memorising the training set — that gap is overfitting, and ` +
			`you can watch it open on the loss curve.`,
	},
	{
		Key: "perplexity", Group: "Training metrics", Title: "Perplexity",
		Body: `Just <code>e^loss</code>, restated as a count: "the model is as uncertain as if it were ` +
			`choosing uniformly among this many tokens".<br><br>` +
			`A perplexity of 1 is certainty. A perplexity equal to the vocabulary size is a model that has ` +
			`learned nothing. It carries no information the loss does not, but it is easier to hold in your head.`,
	},
	{
		Key: "bits-byte", Group: "Training metrics", Title: "Bits per byte",
		Body: `The headline number, and the only one on this page comparable across tokenizers.<br><br>` +
			`Per-token loss is <em>not</em> comparable: a tokenizer with bigger tokens has a harder job per ` +
			`token and shows a higher loss while being strictly better overall. Dividing by bytes of source ` +
			`text removes the tokenizer from the denominator entirely.<br><br>` +
			`It is literally a compression rate — how many bits this model would need to store one byte of ` +
			`English. Raw text is 8. A good character model reaches about 1.5. Frontier models are near 0.6.`,
	},
	{
		Key: "compression", Group: "Training metrics", Title: "Compression ratio",
		Body: `The same figure as bits/byte, read the other way: <code>8 / bits-per-byte</code>. How much ` +
			`smaller the text would be if compressed using this model's predictions. Prediction and ` +
			`compression are the same problem.`,
	},
	{
		Key: "lr", Group: "Training metrics", Title: "Learning rate",
		Body: `How far each step moves the parameters. It is not constant: it warms up from near zero over ` +
			`the first steps, then decays along a cosine to near zero at the end.<br><br>` +
			`The warmup exists because the parameters start random, so the earliest gradients point in ` +
			`largely arbitrary directions and a big step in an arbitrary direction can wreck the run. The ` +
			`decay exists because late training is fine adjustment, and a step size that was right at the ` +
			`start will overshoot.<br><br>` +
			`Set the peak with <code>-lr</code>.`,
	},
	{
		Key: "grad-norm", Group: "Training metrics", Title: "Gradient norm",
		Body: `The overall magnitude of the update the optimiser wants to make, across all parameters at once.<br><br>` +
			`Watch this one. A sudden spike is the earliest warning that training is about to diverge — it ` +
			`shows up well before the loss reacts. Gradients are clipped to a maximum of 1.0 here, which is ` +
			`what usually saves a run that would otherwise blow up.`,
	},
	{
		Key: "throughput", Group: "Training metrics", Title: "Throughput",
		Body: `Tokens processed per second, forward and backward pass together. Purely a speed measure — it ` +
			`says nothing about whether the model is learning.<br><br>` +
			`This trainer is pure Go on the CPU with no BLAS and no GPU, so the number is modest by design. ` +
			`The point of the project is that every operation is readable, not that it is fast.`,
	},
	{
		Key: "elapsed", Group: "Training metrics", Title: "Elapsed and ETA",
		Body: `Wall-clock time since training started, and a projection of the remaining time from the ` +
			`average step rate so far. The estimate is rough early on, when few steps have been timed.`,
	},

	// -----------------------------------------------------------------------
	{
		Key: "curve", Group: "Loss curve", Title: "Reading the loss curve",
		Body: `Two series: <b>train</b> (solid) measured on the batches being trained on, and <b>val</b> ` +
			`(dashed, with dots at each evaluation) measured on held-out text.<br><br>` +
			`What to look for — a steep initial drop as the model learns letter frequencies; a long slow ` +
			`decline as it learns actual structure; and the gap between the two lines. While they fall ` +
			`together the model is generalising. When they separate, it has started memorising.`,
	},
	{
		Key: "curve-log", Group: "Loss curve", Title: "Why the y axis is logarithmic",
		Body: `Loss falls fast and then crawls. On a linear axis the whole interesting part of training — the ` +
			`long tail where the model moves from letter frequencies to something like language — is ` +
			`squashed into a flat line at the bottom.<br><br>` +
			`A log axis gives each halving of the loss the same vertical space, which is the right way to ` +
			`look at progress that is multiplicative rather than additive.`,
	},

	// -----------------------------------------------------------------------
	{
		Key: "samples", Group: "Samples", Title: "Generated samples",
		Body: `Text the model generates from scratch, every <code>-sample-every</code> steps, newest first.<br><br>` +
			`These are more informative than the loss number, not less. Loss cannot distinguish "learning ` +
			`English" from "learning to emit the most common token" — both lower it. The samples can. Expect ` +
			`to watch them pass through noise, then plausible letter runs, then word-shaped nonsense, then ` +
			`real words, then something with the rhythm of the corpus.`,
	},

	// -----------------------------------------------------------------------
	{
		Key: "model", Group: "Model", Title: "Model architecture",
		Body: `A decoder-only transformer — the GPT architecture, at small scale. Text goes in as token ids, ` +
			`each id becomes a learned vector, position information is added, and then a stack of identical ` +
			`blocks refines those vectors before a final projection scores every possible next token.`,
	},
	{
		Key: "layers", Group: "Model", Title: "Layers",
		Body: `How many transformer blocks are stacked. Each block does the same two things: attention (look ` +
			`at earlier tokens and gather what is relevant) followed by a small feed-forward network (think ` +
			`about what was gathered).<br><br>` +
			`Depth is roughly how many rounds of that refinement the model gets. Set with <code>-layers</code>.`,
	},
	{
		Key: "heads", Group: "Model", Title: "Attention heads",
		Body: `Attention is run several times in parallel per layer, each head with its own learned ` +
			`projections, and the results concatenated.<br><br>` +
			`One head can only attend to one thing at a time. Multiple heads let a position simultaneously ` +
			`attend to, say, the subject of the sentence and the immediately preceding word. Set with ` +
			`<code>-heads</code>.`,
	},
	{
		Key: "embd", Group: "Model", Title: "Embedding width",
		Body: `The size of the vector representing each token as it moves through the network — the width of ` +
			`the whole model. Every layer reads and writes vectors of this size.<br><br>` +
			`Wider means more capacity per position and quadratically more compute. Set with <code>-embd</code>.`,
	},
	{
		Key: "context", Group: "Model", Title: "Context length",
		Body: `The maximum number of tokens the model can attend to at once. Anything further back does not ` +
			`exist as far as the model is concerned.<br><br>` +
			`With a character tokenizer, 128 tokens is 128 characters — barely two lines. This is why the ` +
			`samples lose the thread of a sentence. Set with <code>-context</code>.`,
	},
	{
		Key: "tie", Group: "Model", Title: "Weight tying",
		Body: `The matrix mapping token ids to vectors on the way in, and the matrix scoring tokens on the way ` +
			`out, are the same matrix.<br><br>` +
			`It saves a large chunk of the parameters — often most of them in a small model — and usually ` +
			`improves results, on the reasoning that "which vector means <em>cat</em>" and "which vector ` +
			`predicts <em>cat</em>" ought to be the same question.`,
	},
	{
		Key: "norm", Group: "Model", Title: "Normalisation",
		Body: `Rescales the vector at each position before every sub-layer, so activations cannot drift to ` +
			`extreme magnitudes as they pass through the stack. Without it, deep networks are effectively ` +
			`untrainable.<br><br>` +
			`<code>rms</code> is the modern default: it only rescales, skipping the mean subtraction that ` +
			`<code>layer</code> norm does, which turns out to cost nothing and be faster.`,
	},
	{
		Key: "activation", Group: "Model", Title: "Activation",
		Body: `The non-linearity inside each feed-forward block. Without one, stacking layers would be ` +
			`pointless — a chain of matrix multiplications collapses into a single matrix multiplication.<br><br>` +
			`<code>gelu</code> and <code>silu</code> are both smooth variants of ReLU; the difference between ` +
			`them is small in practice.`,
	},
	{
		Key: "dropout", Group: "Model", Title: "Dropout",
		Body: `During training only, a fraction of activations are randomly zeroed at each step. It stops the ` +
			`model from leaning too hard on any single pathway, which is a cheap and effective guard against ` +
			`memorising the training set. It is switched off entirely during evaluation and generation.`,
	},

	// -----------------------------------------------------------------------
	{
		Key: "run-start", Group: "Starting a run", Title: "What Start does",
		Body: `Stops whatever is running, throws away the current model, builds a new one from these settings ` +
			`and begins training it. There is no undo — the weights in memory are gone.<br><br>` +
			`Building happens before training and is the slow part: the corpus is loaded and the tokenizer is ` +
			`trained from scratch. For BPE over a megabyte that is a few seconds during which the dashboard ` +
			`says <em>Building</em>.`,
	},
	{
		Key: "run-replaces", Group: "Starting a run", Title: "One run at a time",
		Body: `The dashboard shows a single run. Starting a new one clears the loss curve, the metrics and the ` +
			`samples, because a chart mixing two runs with different settings would be actively misleading ` +
			`about what caused what.<br><br>` +
			`The Playground and Chat pages follow the newest model, so immediately after starting they are ` +
			`generating from a model that has learned nothing yet.`,
	},
	{
		Key: "batch", Group: "Starting a run", Title: "Batch size",
		Body: `How many sequences each step trains on at once. The gradient is averaged over all of them, so a ` +
			`bigger batch gives a less noisy estimate of which direction to move — and costs proportionally ` +
			`more compute and memory per step.<br><br>` +
			`Small batches are not purely a compromise: the noise acts a little like regularisation. But ` +
			`below about 8 the loss curve becomes hard to read.`,
	},
	{
		Key: "weight-decay", Group: "Starting a run", Title: "Weight decay",
		Body: `Pulls every weight slightly towards zero on each step, so a parameter has to keep earning its ` +
			`magnitude. A standard guard against fitting the training set too closely.<br><br>` +
			`This is AdamW — the W is precisely that decay is applied directly to the weights rather than ` +
			`folded into the gradient, which is the fix that made Adam behave properly with it.`,
	},
	{
		Key: "eval-every", Group: "Starting a run", Title: "Evaluate every N steps",
		Body: `How often to measure loss on held-out text. Evaluation runs the model over the validation split ` +
			`with dropout off, so it costs real time — every 100 steps is a reasonable trade.<br><br>` +
			`Set to 0 to never evaluate. The validation line and bits/byte then stay empty, which throws away ` +
			`the only honest signal you have.`,
	},
	{
		Key: "sample-every", Group: "Starting a run", Title: "Sample every N steps",
		Body: `How often to generate text from the model mid-training and post it to the Samples panel.<br><br>` +
			`Cheap, and the single most informative thing on the dashboard: the loss number cannot tell you ` +
			`<em>what</em> the model learned, and the samples can. Set to 0 to disable.`,
	},

	// -----------------------------------------------------------------------
	{
		Key: "tok-explorer", Group: "Tokenizer", Title: "The tokenizer explorer",
		Body: `The same text, split by several tokenizers at once. Reading that BPE "merges frequent pairs" ` +
			`conveys far less than seeing <code>unbelievable</code> break into pieces while <code>the</code> ` +
			`stays whole.<br><br>` +
			`Each coloured box is one token — one integer the model actually sees. Hover a box for its id and ` +
			`position.`,
	},
	{
		Key: "tok-colour", Group: "Tokenizer", Title: "Token colours",
		Body: `Colour is derived from the token id, not assigned in sequence. So the same token is always the ` +
			`same colour, everywhere on the page, and repeated tokens are visible at a glance.`,
	},
	{
		Key: "bytes-per-token", Group: "Tokenizer", Title: "Bytes per token",
		Body: `The compression the tokenizer achieves: source bytes divided by token count.<br><br>` +
			`Higher is better, because it means more text fits in the same context window and each step of ` +
			`training covers more material. A byte tokenizer is pinned at 1.0 by definition. BPE on English ` +
			`reaches 3–4. Feed a corpus-trained tokenizer text in another language and watch it collapse back ` +
			`towards 1.`,
	},
	{
		Key: "tok-byte", Group: "Tokenizer", Title: "Byte tokenizer",
		Body: `One token per byte, 256 ids, no training. The floor: it can represent any text ever written, ` +
			`including emoji and languages absent from the corpus, and it compresses nothing at all. Useful ` +
			`as the baseline every other tokenizer is measured against.`,
	},
	{
		Key: "tok-char", Group: "Tokenizer", Title: "Character tokenizer",
		Body: `One token per distinct character in the corpus — around 65 for Shakespeare. The default here, ` +
			`and the right choice for a small model: the vocabulary is tiny, so the output layer is cheap and ` +
			`every token is seen many times during training.<br><br>` +
			`The cost is that sequences are long. Every character spends a full step of the model, so 128 ` +
			`tokens of context is only 128 characters. It is also <em>lossy</em> on characters that never ` +
			`appeared in the corpus.`,
	},
	{
		Key: "tok-word", Group: "Tokenizer", Title: "Word tokenizer",
		Body: `One token per whole word, capped at the most frequent N. Compresses well, but it cannot ` +
			`represent anything outside its list — every unseen word becomes a single unknown token, and the ` +
			`information is simply gone. This is the failure BPE was invented to fix.`,
	},
	{
		Key: "tok-bpe", Group: "Tokenizer", Title: "BPE (byte pair encoding)",
		Body: `Starts from bytes and repeatedly merges the most frequent adjacent pair into a new token, for ` +
			`as many merges as you ask for. Common words end up as single tokens; rare ones fall back to ` +
			`pieces; nothing is ever unrepresentable.<br><br>` +
			`This is what real language models use. Try a rare or invented word and watch it fragment while ` +
			`ordinary words stay whole — and note that a word with a leading space is a <em>different token</em> ` +
			`from the same word without one, which is correct: a word starting a line really is a different ` +
			`thing from one mid-sentence.`,
	},
	{
		Key: "merges", Group: "Tokenizer", Title: "BPE merge count",
		Body: `How many times to merge the most frequent adjacent pair when training the tokenizer. It sets ` +
			`the vocabulary size and therefore the compression: more merges means longer tokens, fewer of ` +
			`them, and more text per unit of context.<br><br>` +
			`The cost is a wider output layer and fewer examples of each token during training. For a corpus ` +
			`this size, somewhere around 512–2048 is the interesting range.`,
	},
	{
		Key: "pretok", Group: "Tokenizer", Title: "Pre-tokenize on word boundaries",
		Body: `Splits the text at word boundaries before BPE starts merging, so no token can ever span a space.<br><br>` +
			`Without it, BPE will happily learn <code>of the</code> as one token because that pair is frequent. ` +
			`That compresses well and generalises badly: the model then has no way to represent ` +
			`<code>of</code> followed by anything else using the same pieces. Every real tokenizer does this.`,
	},
	{
		Key: "word-vocab", Group: "Tokenizer", Title: "Word vocabulary size",
		Body: `How many of the most frequent whole words the word tokenizer keeps. Everything outside that list ` +
			`collapses to a single unknown token and its content is irreversibly lost.<br><br>` +
			`Raising it shrinks that loss but never removes it — there is always a next rarest word. That is ` +
			`the structural problem with word tokenizers, and why BPE replaced them.`,
	},
	{
		Key: "tok-trained", Group: "Tokenizer", Title: "This model's tokenizer",
		Body: `The row the model was actually trained with. Every other row on this page is shown for ` +
			`comparison only — feeding the model ids from a different tokenizer would produce noise, because ` +
			`it learned what each id means during training.`,
	},

	// -----------------------------------------------------------------------
	{
		Key: "prompt", Group: "Generation", Title: "Prompt",
		Body: `The text the model continues. A base model does <em>completion</em>, not conversation: given ` +
			`"What is 2+2?" it will continue with more questions, because that is what its training text ` +
			`looks like.<br><br>` +
			`Give it something to continue — an opening line, a character name, the start of a speech.`,
	},
	{
		Key: "temperature", Group: "Generation", Title: "Temperature",
		Body: `Divides the scores before they become probabilities. Below 1 sharpens the distribution towards ` +
			`the most likely token; above 1 flattens it. At 0 generation becomes deterministic — always the ` +
			`single most likely token.<br><br>` +
			`Push it to 1.5 and watch coherence collapse. Temperature adds no information; it only trades ` +
			`coherence for variety, and a small model has little coherence to spare.`,
	},
	{
		Key: "topk", Group: "Generation", Title: "Top-k",
		Body: `Before sampling, discard everything outside the k highest-scoring tokens. A blunt guard against ` +
			`the long tail of nonsense the model assigns small but non-zero probability to.<br><br>` +
			`Blunt because k is fixed: the same k applies where the model is certain and where it genuinely ` +
			`has no idea. Set to 0 to disable.`,
	},
	{
		Key: "topp", Group: "Generation", Title: "Top-p (nucleus)",
		Body: `Keep the smallest set of tokens whose probabilities sum to p, and sample from those.<br><br>` +
			`Better than top-k in principle because it adapts: where the model is confident the nucleus is ` +
			`one or two tokens, and where it is genuinely uncertain it widens to admit real alternatives. A ` +
			`fixed k does the wrong thing in both of those cases.`,
	},
	{
		Key: "repeat", Group: "Generation", Title: "Repeat penalty",
		Body: `Reduces the score of tokens that appeared in the recent window, to break loops.<br><br>` +
			`It is a crutch, and worth naming as one. It papers over a model that has not learned enough to ` +
			`avoid repeating itself. Needing to raise it is a signal about the model, not a knob to tune away. ` +
			`1.0 disables it.`,
	},
	{
		Key: "maxtokens", Group: "Generation", Title: "Max tokens",
		Body: `How many tokens to generate before stopping. With a character tokenizer this is roughly a ` +
			`character count, so 300 is a short paragraph. Generation is sequential — each token requires a ` +
			`full pass of the model — so this is also directly how long you will wait.`,
	},
	{
		Key: "seed", Group: "Generation", Title: "Seed",
		Body: `Fixes the random number generator used for sampling. The same prompt, settings and seed always ` +
			`produce exactly the same text.<br><br>` +
			`This is what makes the other controls investigable: change one knob at a time with the seed ` +
			`held fixed, and any difference you see is attributable to that knob rather than to luck.`,
	},

	// -----------------------------------------------------------------------
	{
		Key: "chat", Group: "Chat", Title: "Why chat needs a different model",
		Body: `A base model continues text; it does not take turns. Turn-taking is not something pretraining ` +
			`produces — it comes from a second stage, supervised fine-tuning, on data formatted as ` +
			`conversations with explicit markers for where each turn begins and ends.<br><br>` +
			`Build one with the form on this page, or load a previously fine-tuned checkpoint from the ` +
			`<b>Checkpoints</b> page.`,
	},
	{
		Key: "chat-stop", Group: "Chat", Title: "Stopping at the end of a turn",
		Body: `Generation halts at the special end-of-turn token the fine-tuned model learned to emit. Without ` +
			`that stop, a chat model trained on multi-turn data will cheerfully continue the conversation on ` +
			`<em>both</em> sides, inventing your next message. Knowing when to stop is a learned behaviour ` +
			`like any other.`,
	},
	{
		Key: "chat-temperature", Group: "Chat", Title: "Why temperature is lower here",
		Body: `It defaults to 0.3 here against the playground's 0.8. A factual question has one right answer, ` +
			`so variety is pure downside — whereas for open-ended text generation variety is the entire point. ` +
			`Same model, opposite setting, because the task is different.`,
	},

	// -----------------------------------------------------------------------
	{
		Key: "fingerprint", Group: "Corpora", Title: "Fingerprints and the manifest",
		Body: `Every corpus written here is recorded with its size and a content hash. This is what makes a ` +
			`result traceable: two runs that disagree are usually two runs on subtly different data — a ` +
			`corpus re-downloaded after the source changed, or regenerated with another seed — and without ` +
			`a hash that is indistinguishable from the model behaving differently.<br><br>` +
			`The manifest is append-only. Deleting a corpus leaves its line in place, because the point of ` +
			`the record is to explain a number you wrote down weeks ago.`,
	},
	{
		Key: "synthetic", Group: "Corpora", Title: "Synthetic tasks",
		Body: `Generated locally, with a definite right answer for every line. That gives two things natural ` +
			`text cannot.<br><br>` +
			`First, <b>exact accuracy</b>: "94% of sums correct" is unambiguous in a way that a loss of 0.42 ` +
			`is not, and you can read the failures. Second, a <b>knowable entropy floor</b> — on a task whose ` +
			`answer is fully determined by the prompt, a perfect model reaches zero loss on the answer ` +
			`tokens, so any residual loss is real error rather than inherent ambiguity.<br><br>` +
			`They also train in seconds, which makes them the right thing to iterate on when something is wrong.`,
	},
	{
		Key: "grokking", Group: "Corpora", Title: "Grokking (the modadd task)",
		Body: `Modular addition has only <code>modulus²</code> distinct questions, few enough to memorise ` +
			`outright. So the model memorises first: training accuracy saturates while validation sits at ` +
			`chance, and the training loss flattens as though the run were finished.<br><br>` +
			`Then, often thousands of steps later, validation accuracy <em>jumps</em> to near-perfect. The ` +
			`model has found the actual structure. It is the clearest demonstration available that ` +
			`memorisation and generalisation are separate events, and it is why "the loss stopped improving" ` +
			`is not the same as "the model stopped learning".<br><br>` +
			`Give it many more steps than feels reasonable, and watch validation rather than training.`,
	},

	// -----------------------------------------------------------------------
	{
		Key: "checkpoint", Group: "Checkpoints", Title: "What a checkpoint is",
		Body: `The learned weights, the optimiser's momentum estimates, and a metadata header recording the ` +
			`architecture, the step count and the corpus fingerprint.<br><br>` +
			`The optimiser state is included deliberately: resuming without it restarts Adam's estimates at ` +
			`zero, and the first steps after a resume are then badly scaled, producing a loss spike that ` +
			`looks exactly like a corrupt checkpoint.`,
	},
	{
		Key: "ckpt-tokenizer", Group: "Checkpoints", Title: "Why the tokenizer travels with it",
		Body: `A checkpoint is two files, and they are only meaningful together. The model learned what token ` +
			`id 42 means; load it against a tokenizer that assigns 42 to something else and every weight is ` +
			`pointing at the wrong thing.<br><br>` +
			`The failure mode is the reason this is enforced rather than documented: the model does not ` +
			`crash. It generates fluent-looking nonsense, which is far harder to diagnose than an error. So ` +
			`the two files are written together, deleted together, and the vocabulary sizes are cross-checked ` +
			`before a load is allowed.`,
	},

	// -----------------------------------------------------------------------
	{
		Key: "sft", Group: "Fine-tuning", Title: "Turning a base model into a chat model",
		Body: `A base model does completion, not conversation. Given "What is 2+2?" it continues with more ` +
			`questions, because that is what its training text looks like. Turn-taking is not something ` +
			`pretraining can teach.<br><br>` +
			`Fine-tuning runs in two stages and both are needed. Stage 1 pretrains on the dialogue text so ` +
			`the model learns the vocabulary and phrasing. Stage 2 trains on rendered conversations so it ` +
			`learns structure: where a turn begins, that it should answer rather than continue, and when to ` +
			`stop. Those three behaviours are the entire difference between a base model and a chat model.`,
	},
	{
		Key: "sft-corpus", Group: "Fine-tuning", Title: "Why the world is so small",
		Body: `A handful of animals and their colour, size, home, food and sound. Deliberately narrow, for the ` +
			`same reason the arithmetic corpus is: every answer has a definite correct value, so the model ` +
			`can be scored on exact accuracy rather than on whether its output "looks conversational".<br><br>` +
			`At the scale a CPU-trained toy model reaches, "looks conversational" is a very low bar and a ` +
			`misleading one. The point is not the facts — it is watching a completion model learn to answer.`,
	},
	{
		Key: "sft-stage1", Group: "Fine-tuning", Title: "Stage 1: pretraining",
		Body: `Teaches the model the language before it is asked to learn the format. Fine-tuning straight ` +
			`from random weights asks it to learn English and turn-taking simultaneously, and at this scale ` +
			`it learns neither well.<br><br>` +
			`Set this to 0 to see that for yourself: the result is a model that produces the shape of a ` +
			`conversation with nothing coherent inside it.`,
	},
	{
		Key: "sft-stage2", Group: "Fine-tuning", Title: "Stage 2: supervised fine-tuning",
		Body: `Trains on complete conversations rendered with the special markers, but scores only the ` +
			`assistant's turns. The model still <em>reads</em> the user's turns — it needs them as context — ` +
			`it is simply never rewarded for predicting them.`,
	},
	{
		Key: "sft-mask", Group: "Fine-tuning", Title: "The loss mask",
		Body: `The fraction of token positions actually scored. Worth reading rather than assuming: near 100% ` +
			`means the mask is not being applied and the model is being trained to write the user's messages ` +
			`too; near 0% means it is inverted. Roughly half is what balanced dialogue gives.<br><br>` +
			`Training a model to produce both sides of a conversation is a real and common bug, and this ` +
			`number is the only place it shows up before the model starts doing it.`,
	},
	{
		Key: "sft-lr", Group: "Fine-tuning", Title: "Why the fine-tuning rate is so much lower",
		Body: `Roughly a fifth of the pretraining rate, with no warmup. The model already works; the aim is to ` +
			`adjust its behaviour, not to relearn the language.<br><br>` +
			`A pretraining-sized learning rate here erases what stage 1 taught — <b>catastrophic ` +
			`forgetting</b> — and it shows up as fluent text that completely ignores the question. If that is ` +
			`what you are seeing, this number is the first thing to lower.`,
	},

	// -----------------------------------------------------------------------
	{
		Key: "study", Group: "Tokenizer study", Title: "What the study answers",
		Body: `The benchmark measures compression, speed and unknown rates — all properties of the tokenizer ` +
			`by itself. None of them answers which tokenizer produces the better <em>model</em>.<br><br>` +
			`Compression is necessary but not sufficient: a scheme can compress well and still produce a ` +
			`sequence that is hard to predict. Separating those needs a training run per tokenizer, ranked by ` +
			`bits per byte — which is what this page does.`,
	},
	{
		Key: "matched-compute", Group: "Tokenizer study", Title: "Matched compute, not matched epochs",
		Body: `Every variant sees the same total number of tokens, and the step count is derived from that ` +
			`rather than fixed.<br><br>` +
			`Holding epochs constant instead would be a silent mistake: better compression means fewer tokens ` +
			`per epoch, so the compressed tokenizer would quietly get less training, do worse, and be blamed ` +
			`for it. The comparison would then be measuring the experiment's setup rather than the tokenizer.`,
	},
	{
		Key: "tok-bench", Group: "Tokenizer study", Title: "Reading the benchmark",
		Body: `<b>bytes/token</b> is compression — higher is better, meaning a longer effective context and ` +
			`less compute per unit of content. <b>unk%</b> above zero means information was destroyed at ` +
			`encode time, putting a floor under the achievable loss that no amount of training can lower. ` +
			`<b>exact</b> is whether decoding restores the input; a "NO" means the tokenizer is not modelling ` +
			`the corpus you think it is.<br><br>` +
			`<b>embed params</b> is the hidden cost of a large vocabulary: the embedding table scales with it, ` +
			`and so does the tied output projection. It is why the best compression is not automatically the ` +
			`right choice.`,
	},
}

// helpIndex allows lookup by key; helpGroups preserves authored order for the
// Guide page.
var helpIndex = func() map[string]helpEntry {
	m := make(map[string]helpEntry, len(helpEntries))
	for _, e := range helpEntries {
		m[e.Key] = e
	}
	return m
}()

// helpGroup is one section of the Guide page.
type helpGroup struct {
	Name    string
	Slug    string
	Entries []helpEntry
}

func helpGroups() []helpGroup {
	var out []helpGroup
	for _, e := range helpEntries {
		if len(out) == 0 || out[len(out)-1].Name != e.Group {
			out = append(out, helpGroup{Name: e.Group, Slug: slug(e.Group)})
		}
		out[len(out)-1].Entries = append(out[len(out)-1].Entries, e)
	}
	return out
}

func slug(s string) string {
	return strings.ReplaceAll(strings.ToLower(s), " ", "-")
}

// helpHTML renders the "?" affordance for a key.
//
// Deliberately CSS-only — the bubble is shown by :hover and :focus, with no
// JavaScript involved. That matters because the metrics tiles are replaced
// wholesale by innerHTML on every SSE update; a JS-bound tooltip would need
// re-binding after each swap, and would silently stop working the first time
// someone forgot. It also makes the help keyboard-reachable for free.
func helpHTML(key string) template.HTML { return helpHTMLAt("", key) }

// helpHTMLAt is helpHTML with extra positioning classes on the marker: "rt"
// anchors the bubble to the right edge (for markers near the right of the
// viewport) and "up" opens it upwards.
func helpHTMLAt(pos, key string) template.HTML {
	e, ok := helpIndex[key]
	if !ok {
		// Not silently ignored: a missing key is a bug, and TestHelpKeysResolve
		// fails on this marker rather than letting the UI ship a dead "?".
		return template.HTML(fmt.Sprintf(`<span class="help help-missing" tabindex="0">?<span class="help-bubble">no help text registered for %q</span></span>`,
			html5Escape(key)))
	}
	class := "help"
	if pos != "" {
		class += " " + html5Escape(pos)
	}
	var b strings.Builder
	b.WriteString(`<span class="` + class + `" tabindex="0" role="note" aria-label="Explain: `)
	b.WriteString(html5Escape(e.Title))
	b.WriteString(`">?<span class="help-bubble"><span class="help-title">`)
	b.WriteString(html5Escape(e.Title))
	b.WriteString(`</span>`)
	b.WriteString(e.Body) // authored above, not user input
	b.WriteString(`</span></span>`)
	return template.HTML(b.String())
}

func html5Escape(s string) string {
	return template.HTMLEscapeString(s)
}

// labelled renders a metric label with its help marker attached.
func labelled(label, key string) string {
	return html5Escape(label) + string(helpHTML(key))
}

// tokenizerHelpKey maps a tokenizer's name to its explanation. BPE names carry
// their merge count (bpe-1024-pretok), so the match is by prefix.
func tokenizerHelpKey(name string) string {
	switch {
	case strings.HasPrefix(name, "bpe"):
		return "tok-bpe"
	case name == "char":
		return "tok-char"
	case name == "word":
		return "tok-word"
	case name == "byte":
		return "tok-byte"
	}
	return "tokenizer"
}
