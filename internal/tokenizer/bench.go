package tokenizer

import (
	"sort"
	"time"
)

// Benchmarking tokenizers against each other.
//
// The table this produces answers "which tokenizer, and how many merges?" with
// measurements rather than intuition. What it cannot answer is which tokenizer
// produces the better model — compression is necessary but not sufficient, and
// that question needs a training run per tokenizer, which is what internal/study
// does.

// BenchRow is one tokenizer's measurements on a corpus.
type BenchRow struct {
	Name      string
	Vocab     int
	TrainTime time.Duration

	Tokens        int
	BytesPerToken float64
	UnknownPct    float64

	EncodeMBs float64
	DecodeMBs float64

	// Roundtrips reports whether Decode(Encode(text)) == text. A false here means
	// the tokenizer is not modelling the corpus you think it is: information was
	// destroyed at encode time, and no amount of training recovers it.
	Roundtrips bool

	// EmbedParams is the embedding table size at a fixed width, and the same again
	// for the tied output projection. This is the hidden cost of a large
	// vocabulary, and it is why the widest-vocabulary row is not automatically the
	// one to pick.
	EmbedParams int
}

// BenchConfig configures a comparison run.
type BenchConfig struct {
	// MergeCounts are the BPE sizes to compare. Each is run twice, with and
	// without pre-tokenization.
	MergeCounts []int
	WordVocab   int

	// EmbedDim is the width used to translate vocabulary size into parameters.
	EmbedDim int
}

func (c BenchConfig) withDefaults() BenchConfig {
	if len(c.MergeCounts) == 0 {
		c.MergeCounts = []int{256, 512, 1024, 2048}
	}
	if c.WordVocab == 0 {
		c.WordVocab = 4096
	}
	if c.EmbedDim == 0 {
		c.EmbedDim = 128
	}
	// Sorted so the table reads in size order regardless of how the request
	// arrived, and de-duplicated so a repeated entry does not cost a training run.
	sort.Ints(c.MergeCounts)
	uniq := c.MergeCounts[:0]
	for i, m := range c.MergeCounts {
		if i == 0 || m != c.MergeCounts[i-1] {
			uniq = append(uniq, m)
		}
	}
	c.MergeCounts = uniq
	return c
}

// Bench trains each tokenizer on train and measures it on held.
//
// onProgress is called before each variant, because training a 2048-merge BPE
// over a megabyte takes several seconds and a silent page for half a minute reads
// as a hang.
func Bench(train, held string, cfg BenchConfig, onProgress func(label string, done, total int)) []BenchRow {
	cfg = cfg.withDefaults()

	type job struct {
		label string
		build func() (Tokenizer, time.Duration)
	}
	timed := func(f func() Tokenizer) func() (Tokenizer, time.Duration) {
		return func() (Tokenizer, time.Duration) {
			start := time.Now()
			t := f()
			return t, time.Since(start)
		}
	}

	jobs := []job{
		{"byte", timed(func() Tokenizer { return NewByteLevel(nil) })},
		{"char", timed(func() Tokenizer { return TrainChar(train, nil) })},
		{"word", timed(func() Tokenizer { return TrainWord(train, cfg.WordVocab, nil) })},
	}
	for _, m := range cfg.MergeCounts {
		for _, pre := range []bool{false, true} {
			merges, pretok := m, pre
			label := "bpe"
			if pretok {
				label += "-pretok"
			}
			jobs = append(jobs, job{
				label: label,
				build: timed(func() Tokenizer {
					return TrainBPE(train, BPEConfig{NumMerges: merges, PreTokenize: pretok})
				}),
			})
		}
	}

	rows := make([]BenchRow, 0, len(jobs))
	for i, j := range jobs {
		if onProgress != nil {
			onProgress(j.label, i, len(jobs))
		}
		tok, elapsed := j.build()
		rows = append(rows, measure(tok, held, elapsed, cfg.EmbedDim))
	}
	return rows
}

func measure(tok Tokenizer, held string, trainTime time.Duration, embedDim int) BenchRow {
	// Throughput is measured with a COLD cache for BPE. A warm cache measures map
	// lookups rather than tokenization, and since encoding a corpus for training
	// happens exactly once, cold is the number that matters.
	resetCache := func() {}
	if b, ok := tok.(*BPE); ok {
		resetCache = b.ResetCache
	}

	encodeSecs := repeat(func() {
		resetCache()
		tok.Encode(held)
	})
	ids := tok.Encode(held)
	decodeSecs := repeat(func() { tok.Decode(ids) })

	st := Measure(tok, held)
	mb := float64(len(held)) / (1 << 20)

	return BenchRow{
		Name:          tok.Name(),
		Vocab:         tok.VocabSize(),
		TrainTime:     trainTime,
		Tokens:        st.Tokens,
		BytesPerToken: st.BytesPerToken(),
		UnknownPct:    st.UnknownRate() * 100,
		EncodeMBs:     safeDiv(mb, encodeSecs),
		DecodeMBs:     safeDiv(mb, decodeSecs),
		Roundtrips:    st.Roundtrips,
		EmbedParams:   tok.VocabSize() * embedDim,
	}
}

// repeat runs fn until enough total time has elapsed to measure reliably, then
// returns the per-call duration.
//
// A single call is not measurable: encoding 100 KB can take well under a
// millisecond, at or below the system clock's resolution, and a naive measurement
// then reports either zero or a wildly quantised value.
func repeat(fn func()) float64 {
	const minTotal = 100 * time.Millisecond
	n := 0
	start := time.Now()
	for time.Since(start) < minTotal {
		fn()
		n++
	}
	return time.Since(start).Seconds() / float64(n)
}

func safeDiv(a, b float64) float64 {
	if b == 0 {
		return 0
	}
	return a / b
}
