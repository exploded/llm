// Package metrics provides the measurements used to compare models and
// tokenizers.
//
// The central point of this package is bits per byte. Everything else is
// supporting material.
package metrics

import "math"

// ln2 converts natural-log units (nats, what cross-entropy produces) to bits.
const ln2 = 0.6931471805599453

// BitsPerByte converts a total cross-entropy in nats into bits per byte of the
// original text.
//
// # Why this exists, and why per-token loss is not enough
//
// This is the most important function in the project for answering "is this
// tokenizer better?", and the reason is a trap that is very easy to fall into.
//
// Cross-entropy loss is measured per token. A tokenizer with larger tokens packs
// more text into each one, so each prediction is genuinely harder and the
// per-token loss is higher — even when the tokenizer is strictly better. Compare
// two tokenizers by per-token loss and you will reliably conclude that the worse
// one is better.
//
// Concretely: a byte-level model might reach 1.4 nats/token on Shakespeare, and a
// 1024-merge BPE model 2.8 nats/token. The BPE number is twice as large, and the
// BPE model is the better one — because its tokens average about 3.5 bytes, so it
// spends 2.8/3.5 = 0.8 nats per byte against the byte model's 1.4.
//
// Normalising by the bytes of *original text* removes the tokenizer from the
// denominator entirely, giving a number that is comparable across any
// tokenization whatsoever — including none at all. It is also directly
// interpretable: it is the size, in bits per byte, to which the model could
// compress the text.
func BitsPerByte(totalLossNats float64, totalBytes int) float64 {
	if totalBytes == 0 {
		return 0
	}
	return totalLossNats / ln2 / float64(totalBytes)
}

// BitsPerByteFromMean converts a mean per-token loss into bits per byte, given
// the token and byte counts it was measured over.
func BitsPerByteFromMean(meanLossNats float64, tokens, bytes int) float64 {
	return BitsPerByte(meanLossNats*float64(tokens), bytes)
}

// Perplexity is exp(mean loss): the effective number of equally-likely choices
// the model is deciding between at each token.
//
// Useful for intuition and comparable to published figures, but it inherits the
// same trap as raw loss — it is per token, so it is only comparable between
// models sharing a tokenizer. Never compare perplexity across tokenizers.
func Perplexity(meanLossNats float64) float64 { return math.Exp(meanLossNats) }

// CompressionRatio is how many times smaller the model could make the text,
// relative to the 8 bits per byte it started as.
func CompressionRatio(bitsPerByte float64) float64 {
	if bitsPerByte == 0 {
		return 0
	}
	return 8 / bitsPerByte
}

// LossAccumulator sums loss across batches correctly.
//
// The subtlety it exists to prevent: averaging per-batch averages is wrong
// whenever batches contain different numbers of scored tokens, which happens
// constantly — the last batch of an epoch is short, and supervised fine-tuning
// masks a varying number of positions per batch. Averaging the averages weights a
// 3-token batch as heavily as a 3000-token one.
//
// Accumulating the total loss and the total count, then dividing once at the end,
// is both correct and no harder.
type LossAccumulator struct {
	totalNats  float64
	tokens     int
	bytes      int
	sequences  int
	maxLoss    float64
	minLoss    float64
	haveSample bool
}

// Add records one batch: its mean loss, how many tokens that mean was over, and
// how many bytes of source text those tokens represent.
func (a *LossAccumulator) Add(meanLossNats float64, tokens, bytes int) {
	if tokens == 0 {
		return
	}
	a.totalNats += meanLossNats * float64(tokens)
	a.tokens += tokens
	a.bytes += bytes
	a.sequences++
	if !a.haveSample {
		a.maxLoss, a.minLoss = meanLossNats, meanLossNats
		a.haveSample = true
	} else {
		a.maxLoss = math.Max(a.maxLoss, meanLossNats)
		a.minLoss = math.Min(a.minLoss, meanLossNats)
	}
}

// MeanLoss is the token-weighted mean cross-entropy in nats.
func (a *LossAccumulator) MeanLoss() float64 {
	if a.tokens == 0 {
		return 0
	}
	return a.totalNats / float64(a.tokens)
}

// BitsPerByte is the headline comparable metric.
func (a *LossAccumulator) BitsPerByte() float64 { return BitsPerByte(a.totalNats, a.bytes) }

// Perplexity is exp of the mean loss. Only comparable within one tokenizer.
func (a *LossAccumulator) Perplexity() float64 { return Perplexity(a.MeanLoss()) }

// Tokens returns the number of scored tokens.
func (a *LossAccumulator) Tokens() int { return a.tokens }

// Bytes returns the number of source bytes covered.
func (a *LossAccumulator) Bytes() int { return a.bytes }

// Batches returns how many batches were accumulated.
func (a *LossAccumulator) Batches() int { return a.sequences }

// Range returns the smallest and largest per-batch mean loss seen, which is a
// cheap way to notice that one batch is behaving very differently from the rest.
func (a *LossAccumulator) Range() (min, max float64) { return a.minLoss, a.maxLoss }

// Reset clears the accumulator for reuse between epochs.
func (a *LossAccumulator) Reset() { *a = LossAccumulator{} }

// Accuracy counts exact-match predictions.
//
// For synthetic corpora with ground truth — arithmetic, sorting, a formal grammar
// — this is far more informative than loss. A loss of 0.3 tells you very little;
// "94% of answers exactly correct" tells you precisely where the model stands, and
// it is the metric that makes a synthetic corpus worth having.
type Accuracy struct {
	Correct int
	Total   int
}

// Add records one prediction.
func (a *Accuracy) Add(correct bool) {
	a.Total++
	if correct {
		a.Correct++
	}
}

// Rate is the fraction correct, in [0,1].
func (a *Accuracy) Rate() float64 {
	if a.Total == 0 {
		return 0
	}
	return float64(a.Correct) / float64(a.Total)
}

// Percent is the fraction correct, in [0,100].
func (a *Accuracy) Percent() float64 { return a.Rate() * 100 }

// TokenThroughput measures training speed in tokens per second.
type TokenThroughput struct {
	Tokens  int
	Seconds float64
}

// PerSecond returns tokens per second.
func (t TokenThroughput) PerSecond() float64 {
	if t.Seconds == 0 {
		return 0
	}
	return float64(t.Tokens) / t.Seconds
}
