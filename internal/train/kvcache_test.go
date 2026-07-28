package train

import (
	"math"
	"testing"

	"github.com/exploded/llm/internal/nn"
	"github.com/exploded/llm/internal/rng"
	"github.com/exploded/llm/internal/sample"
	"github.com/exploded/llm/internal/tokenizer"
)

func testModel(vocab int) *nn.GPT {
	return nn.NewGPT(nn.Config{
		VocabSize: vocab, BlockSize: 16, NLayer: 2, NHead: 2, NEmbd: 16,
		Dropout: 0, TieWeights: true, Norm: "rms", Activation: "gelu",
	}, 42)
}

// TestKVCacheMatchesUncached is the correctness gate the KV cache exists under.
//
// The cache is a *second implementation* of the forward pass — it bypasses the
// autograd tape and computes attention with plain loops. Two implementations of
// the same thing will drift unless something holds them together, and a cache that
// silently diverges poisons every generation while the model itself looks perfectly
// fine. This test is what holds them together.
func TestKVCacheMatchesUncached(t *testing.T) {
	const vocab = 24
	m := testModel(vocab)
	r := rng.New(1)

	ids := []int{5, 12, 3, 19, 7, 1, 22, 8}
	cache := NewKVCache(m.Cfg)

	for n := 1; n <= len(ids); n++ {
		prefix := ids[:n]
		cached := cache.Next(m, prefix, r)
		uncached := LogitsUncached(m, prefix, r)

		if len(cached) != len(uncached) {
			t.Fatalf("length %d: cached %d logits, uncached %d", n, len(cached), len(uncached))
		}
		var worst float64
		for i := range cached {
			d := math.Abs(float64(cached[i] - uncached[i]))
			scale := math.Max(math.Abs(float64(uncached[i])), 1)
			if rel := d / scale; rel > worst {
				worst = rel
			}
		}
		// The two paths sum in different orders, so exact equality is not
		// achievable in float32. A real divergence would be orders of magnitude
		// larger than this.
		if worst > 2e-3 {
			t.Errorf("prefix length %d: cached and uncached logits differ by %.3g relative; "+
				"the KV cache has diverged from the reference forward pass", n, worst)
		}
	}
}

// TestKVCacheAcrossContextBoundary checks the cache stays correct when generation
// runs past the context window, where absolute positional embeddings force a
// rebuild.
func TestKVCacheAcrossContextBoundary(t *testing.T) {
	const vocab = 20
	m := testModel(vocab) // BlockSize 16
	r := rng.New(2)

	ids := make([]int, 0, 40)
	cache := NewKVCache(m.Cfg)
	for i := 0; i < 40; i++ {
		ids = append(ids, i%vocab)
		cached := cache.Next(m, ids, r)
		uncached := LogitsUncached(m, ids, r)
		var worst float64
		for j := range cached {
			d := math.Abs(float64(cached[j] - uncached[j]))
			scale := math.Max(math.Abs(float64(uncached[j])), 1)
			worst = math.Max(worst, d/scale)
		}
		if worst > 2e-3 {
			t.Fatalf("at length %d (context %d): divergence %.3g", len(ids), m.Cfg.BlockSize, worst)
		}
	}
}

// TestGenerationDeterministic verifies the same seed produces the same text, which
// the playground relies on for reproducible comparisons.
func TestGenerationDeterministic(t *testing.T) {
	m := testModel(260)
	tok := tokenizer.NewByteLevel(nil)
	cfg := GenerateConfig{
		Prompt: "hello", MaxTokens: 30, UseCache: true,
		Sampling: sample.Config{Temperature: 0.9, TopK: 20, Seed: 7},
	}
	a := Generate(m, tok, cfg)
	b := Generate(m, tok, cfg)
	if a != b {
		t.Errorf("same seed produced different text:\n  %q\n  %q", a, b)
	}
	c := Generate(m, tok, GenerateConfig{
		Prompt: "hello", MaxTokens: 30, UseCache: true,
		Sampling: sample.Config{Temperature: 0.9, TopK: 20, Seed: 8},
	})
	if a == c {
		t.Error("different seeds produced identical text")
	}
}

// TestCachedAndUncachedGenerationAgree checks the two paths produce identical text
// end to end, not merely similar logits.
func TestCachedAndUncachedGenerationAgree(t *testing.T) {
	m := testModel(260)
	tok := tokenizer.NewByteLevel(nil)
	base := GenerateConfig{
		Prompt: "abc", MaxTokens: 40,
		// Greedy, so any logit disagreement large enough to flip an argmax shows
		// up as different text rather than being smoothed over by sampling.
		Sampling: sample.Config{Temperature: 0, Seed: 3},
	}
	withCache := base
	withCache.UseCache = true

	a := Generate(m, tok, base)
	b := Generate(m, tok, withCache)
	if a != b {
		t.Errorf("cached and uncached generation differ:\n  uncached %q\n  cached   %q", a, b)
	}
}

func TestGenerateStopsAtStopToken(t *testing.T) {
	m := testModel(260)
	tok := tokenizer.NewByteLevel(nil)
	// Stop on every token: generation must halt immediately.
	stop := make([]int, 256)
	for i := range stop {
		stop[i] = i
	}
	got := Generate(m, tok, GenerateConfig{
		Prompt: "x", MaxTokens: 50, StopAt: stop, UseCache: true,
		Sampling: sample.Config{Temperature: 0, Seed: 1},
	})
	if got != "" {
		t.Errorf("generation produced %q despite every token being a stop token", got)
	}
}

func TestGenerateRespectsMaxTokens(t *testing.T) {
	m := testModel(260)
	tok := tokenizer.NewByteLevel(nil)
	count := 0
	Stream(m, tok, GenerateConfig{
		Prompt: "hi", MaxTokens: 17, UseCache: true,
		Sampling: sample.Config{Temperature: 0.8, Seed: 1},
	}, func(piece string, id int) bool {
		count++
		return true
	})
	if count != 17 {
		t.Errorf("generated %d tokens, want 17", count)
	}
}

func BenchmarkGenerationCached(b *testing.B) {
	m := nn.NewGPT(nn.DefaultConfig(260), 1)
	tok := tokenizer.NewByteLevel(nil)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		Generate(m, tok, GenerateConfig{Prompt: "hello", MaxTokens: 64, UseCache: true,
			Sampling: sample.Config{Temperature: 0.8, Seed: 1}})
	}
	b.ReportMetric(float64(64*b.N)/b.Elapsed().Seconds(), "tok/s")
}

func BenchmarkGenerationUncached(b *testing.B) {
	m := nn.NewGPT(nn.DefaultConfig(260), 1)
	tok := tokenizer.NewByteLevel(nil)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		Generate(m, tok, GenerateConfig{Prompt: "hello", MaxTokens: 64, UseCache: false,
			Sampling: sample.Config{Temperature: 0.8, Seed: 1}})
	}
	b.ReportMetric(float64(64*b.N)/b.Elapsed().Seconds(), "tok/s")
}
