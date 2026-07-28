// Package eval scores a trained model on held-out text.
//
// The figure that matters is bits per byte. Loss and perplexity are reported
// beside it, but both divide by tokens, so neither can be compared between two
// models that tokenize differently — a tokenizer with larger tokens faces a harder
// per-token problem and scores worse while being better. Bits per byte divides by
// bytes of source text instead, removing the tokenizer from the denominator, and
// is the only number here that means the same thing across runs.
package eval

import (
	"context"
	"fmt"

	"github.com/exploded/llm/internal/autograd"
	"github.com/exploded/llm/internal/data"
	"github.com/exploded/llm/internal/metrics"
	"github.com/exploded/llm/internal/nn"
	"github.com/exploded/llm/internal/rng"
	"github.com/exploded/llm/internal/tokenizer"
)

// Result is everything a run of Run measured.
type Result struct {
	Corpus        string
	Tokenizer     string
	VocabSize     int
	BytesPerToken float64

	Batches int
	Tokens  int
	Bytes   int

	MeanLoss    float64
	MinLoss     float64
	MaxLoss     float64
	Perplexity  float64
	BitsPerByte float64
	Compression float64

	// Warning is set when the corpus does not match the one the model was trained
	// on. Not an error: evaluating against different data is a legitimate thing to
	// do, and is the only way to measure transfer. But the validation split of a
	// corpus the model was never trained on means something quite different from a
	// held-out split of its own, and the two are easy to confuse.
	Warning string
}

// Run measures the model over the corpus's validation split.
func Run(ctx context.Context, model *nn.GPT, tok tokenizer.Tokenizer, corpus *data.Corpus,
	batchSize int, trainedFingerprint string, onProgress func(done, total int)) (Result, error) {

	if tok.VocabSize() != model.Cfg.VocabSize {
		return Result{}, fmt.Errorf(
			"vocabulary mismatch: the model expects %d ids but the tokenizer provides %d",
			model.Cfg.VocabSize, tok.VocabSize())
	}
	if batchSize < 1 {
		batchSize = 16
	}

	res := Result{
		Corpus:    corpus.Name,
		Tokenizer: tok.Name(),
		VocabSize: tok.VocabSize(),
	}
	if trainedFingerprint != "" {
		if fp := data.Fingerprint(corpus.Train + corpus.Val); fp != trainedFingerprint {
			res.Warning = fmt.Sprintf(
				"this corpus fingerprints as %s but the checkpoint was trained on %s — "+
					"the model has seen different data, so this split may overlap its training set",
				fp, trainedFingerprint)
		}
	}

	tokens := data.Tokenize(corpus, tok)
	res.BytesPerToken = tokens.BytesPerToken()

	batches := data.SequentialBatches(tokens.Val, batchSize, model.Cfg.BlockSize, tokens.ValBytes)
	if len(batches) == 0 {
		return Result{}, fmt.Errorf(
			"the validation split tokenizes to %d tokens, too few for a context of %d",
			len(tokens.Val), model.Cfg.BlockSize)
	}

	r := rng.New(1)
	var acc metrics.LossAccumulator
	for i, b := range batches {
		select {
		case <-ctx.Done():
			return Result{}, ctx.Err()
		default:
		}
		// An eval tape does not record operations for backprop, so this uses a
		// fraction of the memory a training step would for the same batch.
		tp := autograd.NewEvalTape()
		logits := model.Forward(tp, b.Inputs, b.Batch, b.Seq, r)
		loss, scored := autograd.CrossEntropyStats(logits.Val, b.Targets)
		acc.Add(loss, scored, b.SourceBytes)
		if onProgress != nil {
			onProgress(i+1, len(batches))
		}
	}

	res.MinLoss, res.MaxLoss = acc.Range()
	res.Batches, res.Tokens, res.Bytes = acc.Batches(), acc.Tokens(), acc.Bytes()
	res.MeanLoss = acc.MeanLoss()
	res.Perplexity = acc.Perplexity()
	res.BitsPerByte = acc.BitsPerByte()
	res.Compression = metrics.CompressionRatio(acc.BitsPerByte())
	return res, nil
}
