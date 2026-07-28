// Package data loads corpora and turns token streams into training batches.
package data

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/exploded/llm/internal/rng"
	"github.com/exploded/llm/internal/tokenizer"
)

// Corpus is a body of text with a train/validation split.
type Corpus struct {
	Name  string
	Train string
	Val   string
}

// Bytes returns the total size of both splits.
func (c *Corpus) Bytes() int { return len(c.Train) + len(c.Val) }

// Split divides text into training and validation portions.
//
// The split is by position, not random: the last valFraction of the text becomes
// validation. Randomly interleaving lines would be badly wrong for language
// modelling — adjacent text is highly correlated, so a shuffled split leaks
// almost the entire validation set into training through its immediate
// neighbours, and validation loss then measures memorisation rather than
// generalisation. A contiguous held-out tail is the honest choice.
func Split(name, text string, valFraction float64) *Corpus {
	if valFraction <= 0 || valFraction >= 1 {
		panic(fmt.Sprintf("data: validation fraction %v must be strictly between 0 and 1", valFraction))
	}
	cut := int(float64(len(text)) * (1 - valFraction))
	// Prefer to cut at a newline so neither split starts mid-word.
	if idx := strings.IndexByte(text[cut:], '\n'); idx >= 0 && cut+idx < len(text)-1 {
		cut += idx + 1
	}
	return &Corpus{Name: name, Train: text[:cut], Val: text[cut:]}
}

// LoadFile reads a corpus from a plain text file and splits it.
func LoadFile(path string, valFraction float64) (*Corpus, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("data: reading corpus: %w", err)
	}
	name := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
	return Split(name, string(b), valFraction), nil
}

// Fingerprint returns a short hash of the corpus content.
//
// Recorded alongside results so that a surprising number can be traced to the
// data it came from. Comparing two runs is meaningless if the corpus silently
// changed between them, and that is easy to do by accident when a fetch step is
// involved.
func Fingerprint(text string) string {
	sum := sha256.Sum256([]byte(text))
	return hex.EncodeToString(sum[:8])
}

// TokenSet is a corpus that has been tokenized and is ready for batching.
type TokenSet struct {
	Train []int
	Val   []int

	// TrainBytes and ValBytes are the byte lengths of the source text, kept so
	// that bits-per-byte can be computed. Without these, the token stream alone
	// cannot tell you how much text it represents, and bits-per-byte — the only
	// tokenizer-independent metric — becomes uncomputable.
	TrainBytes int
	ValBytes   int

	TokenizerName string
	VocabSize     int
}

// Tokenize encodes both splits of a corpus.
func Tokenize(c *Corpus, tok tokenizer.Tokenizer) *TokenSet {
	return &TokenSet{
		Train:         tok.Encode(c.Train),
		Val:           tok.Encode(c.Val),
		TrainBytes:    len(c.Train),
		ValBytes:      len(c.Val),
		TokenizerName: tok.Name(),
		VocabSize:     tok.VocabSize(),
	}
}

// BytesPerToken is the compression achieved on the training split.
func (ts *TokenSet) BytesPerToken() float64 {
	if len(ts.Train) == 0 {
		return 0
	}
	return float64(ts.TrainBytes) / float64(len(ts.Train))
}

// Batch is one training batch: inputs and the next-token targets.
type Batch struct {
	// Inputs is batch*seq token ids, laid out row-major by sequence.
	Inputs []int

	// Targets is the same shape, each entry the token following the
	// corresponding input.
	Targets []int

	Batch int
	Seq   int

	// SourceBytes is how many bytes of original text this batch's targets
	// represent, needed for bits-per-byte.
	SourceBytes int
}

// Tokens returns the number of predicted positions.
func (b *Batch) Tokens() int { return b.Batch * b.Seq }

// Batcher produces training batches from a token stream.
type Batcher struct {
	tokens []int
	batch  int
	seq    int
	rng    *rng.R

	// bytesPerToken converts a token count into an approximate source byte count.
	bytesPerToken float64
}

// NewBatcher creates a batcher over a token stream.
//
// seq is the context length. The stream must contain at least seq+1 tokens,
// because each sequence needs one extra token to serve as the final target.
func NewBatcher(tokens []int, batch, seq int, sourceBytes int, seed uint64) *Batcher {
	if len(tokens) < seq+1 {
		panic(fmt.Sprintf("data: token stream has %d tokens but a context of %d needs at least %d",
			len(tokens), seq, seq+1))
	}
	bpt := 0.0
	if len(tokens) > 0 {
		bpt = float64(sourceBytes) / float64(len(tokens))
	}
	return &Batcher{
		tokens:        tokens,
		batch:         batch,
		seq:           seq,
		rng:           rng.New(seed),
		bytesPerToken: bpt,
	}
}

// Next returns a batch of randomly positioned sequences.
//
// Random offsets rather than a sequential sweep. Sequential batching would make
// consecutive optimiser steps see highly correlated text — the same scene, the
// same speaker — which biases each update towards whatever is local and makes
// the loss curve oscillate with the structure of the document. Random sampling
// decorrelates the batch, and over many steps still covers the corpus uniformly.
func (b *Batcher) Next() *Batch {
	out := &Batch{
		Inputs:  make([]int, b.batch*b.seq),
		Targets: make([]int, b.batch*b.seq),
		Batch:   b.batch,
		Seq:     b.seq,
	}
	maxStart := len(b.tokens) - b.seq - 1
	for i := 0; i < b.batch; i++ {
		start := b.rng.Intn(maxStart + 1)
		copy(out.Inputs[i*b.seq:(i+1)*b.seq], b.tokens[start:start+b.seq])
		copy(out.Targets[i*b.seq:(i+1)*b.seq], b.tokens[start+1:start+b.seq+1])
	}
	out.SourceBytes = int(float64(out.Tokens()) * b.bytesPerToken)
	return out
}

// SequentialBatches returns every non-overlapping batch covering the stream once,
// which is what evaluation needs.
//
// Evaluation must be deterministic and cover the held-out set exactly once.
// Sampling randomly, as training does, would give a different number every time
// it ran and would weight some passages more than others.
func SequentialBatches(tokens []int, batch, seq, sourceBytes int) []*Batch {
	if len(tokens) < seq+1 {
		return nil
	}
	bpt := float64(sourceBytes) / float64(len(tokens))
	var out []*Batch
	// Each sequence consumes seq tokens and needs one more for its final target.
	stride := seq
	perBatch := batch * stride

	for start := 0; start+stride+1 <= len(tokens); start += perBatch {
		n := 0
		bt := &Batch{Batch: 0, Seq: seq}
		for i := 0; i < batch; i++ {
			off := start + i*stride
			if off+seq+1 > len(tokens) {
				break
			}
			bt.Inputs = append(bt.Inputs, tokens[off:off+seq]...)
			bt.Targets = append(bt.Targets, tokens[off+1:off+seq+1]...)
			n++
		}
		if n == 0 {
			break
		}
		bt.Batch = n
		bt.SourceBytes = int(float64(bt.Tokens()) * bpt)
		out = append(out, bt)
	}
	return out
}
