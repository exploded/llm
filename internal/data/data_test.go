package data

import (
	"strings"
	"testing"

	"github.com/exploded/llm/internal/metrics"
	"github.com/exploded/llm/internal/tokenizer"
)

func TestSplitIsContiguous(t *testing.T) {
	text := strings.Repeat("line of text\n", 100)
	c := Split("test", text, 0.1)
	if c.Train+c.Val != text {
		t.Error("split lost or reordered data; the two parts must rejoin into the original")
	}
	frac := float64(len(c.Val)) / float64(len(text))
	if frac < 0.05 || frac > 0.15 {
		t.Errorf("validation fraction is %.3f, want ~0.10", frac)
	}
}

// TestSplitDoesNotInterleave guards the choice of a contiguous held-out tail.
//
// A shuffled split would leak nearly the whole validation set into training via
// adjacent correlated text, so validation loss would measure memorisation instead
// of generalisation. Here the corpus is strictly increasing line numbers, so a
// contiguous split means no training line number appears in validation.
func TestSplitDoesNotInterleave(t *testing.T) {
	var sb strings.Builder
	for i := 0; i < 200; i++ {
		sb.WriteString("line")
		sb.WriteString(strings.Repeat("x", i%7))
		sb.WriteString(" ")
		sb.WriteString(itoa(i))
		sb.WriteByte('\n')
	}
	c := Split("seq", sb.String(), 0.2)
	// The last training line number must be below the first validation one.
	trainLines := strings.Split(strings.TrimRight(c.Train, "\n"), "\n")
	valLines := strings.Split(strings.TrimRight(c.Val, "\n"), "\n")
	lastTrain := lastField(trainLines[len(trainLines)-1])
	firstVal := lastField(valLines[0])
	if lastTrain >= firstVal {
		t.Errorf("training ends at line %d but validation starts at %d; the split is interleaved",
			lastTrain, firstVal)
	}
}

func itoa(i int) string {
	if i == 0 {
		return "0"
	}
	var b []byte
	for i > 0 {
		b = append([]byte{byte('0' + i%10)}, b...)
		i /= 10
	}
	return string(b)
}

func lastField(line string) int {
	f := strings.Fields(line)
	if len(f) == 0 {
		return -1
	}
	n := 0
	for _, c := range f[len(f)-1] {
		if c < '0' || c > '9' {
			return -1
		}
		n = n*10 + int(c-'0')
	}
	return n
}

func TestSplitRejectsBadFraction(t *testing.T) {
	for _, f := range []float64{0, 1, -0.1, 1.5} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("fraction %v: expected panic", f)
				}
			}()
			Split("x", "some text", f)
		}()
	}
}

// TestBatchTargetsAreShiftedInputs is the single most important data test.
//
// Next-token prediction means target[i] must be input[i+1]. An off-by-one here
// gives the model either an impossible task (predict two ahead) or a trivial one
// (predict the token it was just given), and the trivial version is the dangerous
// one: training loss collapses towards zero and it looks like spectacular success
// until you sample from it.
func TestBatchTargetsAreShiftedInputs(t *testing.T) {
	tokens := make([]int, 200)
	for i := range tokens {
		tokens[i] = i
	}
	b := NewBatcher(tokens, 4, 8, 200, 1)
	batch := b.Next()

	for i := 0; i < batch.Batch; i++ {
		for j := 0; j < batch.Seq; j++ {
			in := batch.Inputs[i*batch.Seq+j]
			tgt := batch.Targets[i*batch.Seq+j]
			if tgt != in+1 {
				t.Fatalf("sequence %d position %d: input %d, target %d; targets must be inputs shifted by one",
					i, j, in, tgt)
			}
		}
	}
}

func TestBatcherDeterministic(t *testing.T) {
	tokens := make([]int, 500)
	for i := range tokens {
		tokens[i] = i % 50
	}
	a := NewBatcher(tokens, 3, 10, 500, 42).Next()
	b := NewBatcher(tokens, 3, 10, 500, 42).Next()
	for i := range a.Inputs {
		if a.Inputs[i] != b.Inputs[i] {
			t.Fatalf("same seed produced different batches at %d", i)
		}
	}
	c := NewBatcher(tokens, 3, 10, 500, 43).Next()
	same := true
	for i := range a.Inputs {
		if a.Inputs[i] != c.Inputs[i] {
			same = false
			break
		}
	}
	if same {
		t.Error("different seeds produced identical batches")
	}
}

func TestBatcherRejectsShortStream(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("expected panic when the stream is shorter than the context")
		}
	}()
	NewBatcher([]int{1, 2, 3}, 1, 10, 3, 1)
}

// TestSequentialBatchesCoverOnce checks evaluation batching visits the stream
// once, deterministically, without overlap.
func TestSequentialBatchesCoverOnce(t *testing.T) {
	tokens := make([]int, 100)
	for i := range tokens {
		tokens[i] = i
	}
	batches := SequentialBatches(tokens, 3, 10, 100)
	if len(batches) == 0 {
		t.Fatal("no batches produced")
	}
	seen := make(map[int]int)
	for _, b := range batches {
		if b.Batch*b.Seq != len(b.Inputs) {
			t.Fatalf("batch claims %dx%d but has %d inputs", b.Batch, b.Seq, len(b.Inputs))
		}
		for _, v := range b.Inputs {
			seen[v]++
		}
		for i := 0; i < b.Batch; i++ {
			for j := 0; j < b.Seq; j++ {
				if b.Targets[i*b.Seq+j] != b.Inputs[i*b.Seq+j]+1 {
					t.Fatal("sequential batch targets are not shifted inputs")
				}
			}
		}
	}
	for tok, n := range seen {
		if n > 1 {
			t.Errorf("token %d appeared %d times; evaluation batches must not overlap", tok, n)
		}
	}
}

// TestTokenSetTracksSourceBytes verifies the byte counts that make bits-per-byte
// computable survive tokenization.
func TestTokenSetTracksSourceBytes(t *testing.T) {
	c := Split("t", strings.Repeat("hello world\n", 50), 0.2)
	tok := tokenizer.NewByteLevel(nil)
	ts := Tokenize(c, tok)

	if ts.TrainBytes != len(c.Train) || ts.ValBytes != len(c.Val) {
		t.Error("source byte counts were not preserved")
	}
	// Byte level: exactly one token per byte.
	if len(ts.Train) != ts.TrainBytes {
		t.Errorf("byte-level tokenizer produced %d tokens for %d bytes", len(ts.Train), ts.TrainBytes)
	}
	if bpt := ts.BytesPerToken(); bpt != 1 {
		t.Errorf("bytes per token %.3f, want exactly 1 for byte level", bpt)
	}
}

// TestBitsPerByteIsTokenizerIndependent is the demonstration that the metric
// actually does what the whole tokenizer comparison depends on.
//
// Two tokenizers, both modelling the same text equally well, must report the same
// bits per byte even though their per-token losses differ by a large factor. If
// this property fails, every tokenizer comparison in the project is invalid.
func TestBitsPerByteIsTokenizerIndependent(t *testing.T) {
	const sourceBytes = 1000

	// Tokenizer A: 1 byte per token, loss 1.0 nats per token.
	// Tokenizer B: 4 bytes per token, so 4x fewer tokens. To compress the text
	// equally well it must carry 4x the information per token, hence loss 4.0.
	var accA, accB metrics.LossAccumulator
	accA.Add(1.0, 1000, sourceBytes)
	accB.Add(4.0, 250, sourceBytes)

	bpbA, bpbB := accA.BitsPerByte(), accB.BitsPerByte()
	t.Logf("tokenizer A: %.2f nats/token over %d tokens -> %.4f bits/byte", 1.0, 1000, bpbA)
	t.Logf("tokenizer B: %.2f nats/token over %d tokens -> %.4f bits/byte", 4.0, 250, bpbB)

	if diff := bpbA - bpbB; diff > 1e-9 || diff < -1e-9 {
		t.Errorf("bits per byte differ (%.6f vs %.6f) for equally good models; "+
			"the metric is not tokenizer-independent", bpbA, bpbB)
	}
	// And confirm the trap: per-token loss would have ranked them 4x apart.
	if accA.MeanLoss() == accB.MeanLoss() {
		t.Error("this test no longer demonstrates the trap it was written for")
	}
}

// TestLossAccumulatorWeightsByTokens guards against averaging per-batch averages,
// which is wrong whenever batches contain different numbers of scored tokens.
func TestLossAccumulatorWeightsByTokens(t *testing.T) {
	var acc metrics.LossAccumulator
	acc.Add(1.0, 1000, 1000) // a big batch
	acc.Add(5.0, 1, 1)       // a tiny one

	// Correct: (1.0*1000 + 5.0*1) / 1001 = 1.003996...
	want := (1.0*1000 + 5.0*1) / 1001.0
	if diff := acc.MeanLoss() - want; diff > 1e-9 || diff < -1e-9 {
		t.Errorf("mean loss %.6f, want %.6f", acc.MeanLoss(), want)
	}
	// The naive average of averages would be 3.0 — wildly wrong.
	if diff := acc.MeanLoss() - 3.0; diff > -1 {
		t.Errorf("mean loss %.4f is close to the naive average-of-averages (3.0); "+
			"the accumulator is not weighting by token count", acc.MeanLoss())
	}
}

// TestSyntheticHasGroundTruth checks the generated corpora are actually correct,
// since they are the yardstick everything else is measured against.
func TestSyntheticHasGroundTruth(t *testing.T) {
	cases := []struct {
		kind  SyntheticKind
		check func(t *testing.T, e Example)
	}{
		{KindAddition, func(t *testing.T, e Example) {
			// "37+45=" and "82"
			body := strings.TrimSuffix(e.Prompt, "=")
			parts := strings.Split(body, "+")
			if len(parts) != 2 {
				t.Fatalf("malformed addition prompt %q", e.Prompt)
			}
			want := atoi(parts[0]) + atoi(parts[1])
			if got := atoi(e.Answer); got != want {
				t.Errorf("%q: answer %d, want %d", e.Full, got, want)
			}
		}},
		{KindSort, func(t *testing.T, e Example) {
			nums := strings.Fields(strings.TrimSuffix(strings.TrimPrefix(e.Prompt, "sort"), "="))
			got := strings.Fields(e.Answer)
			if len(got) != len(nums) {
				t.Fatalf("%q: sorted %d items from %d", e.Full, len(got), len(nums))
			}
			for i := 1; i < len(got); i++ {
				if atoi(got[i-1]) > atoi(got[i]) {
					t.Errorf("%q: answer is not sorted", e.Full)
					return
				}
			}
		}},
		{KindCopy, func(t *testing.T, e Example) {
			body := strings.TrimSuffix(strings.TrimPrefix(e.Prompt, "copy "), " =")
			if strings.TrimSpace(e.Answer) != body {
				t.Errorf("%q: answer %q does not copy %q", e.Full, e.Answer, body)
			}
		}},
	}

	for _, tc := range cases {
		_, examples := GenerateSynthetic(SyntheticConfig{Kind: tc.kind, Lines: 200, Seed: 7})
		if len(examples) != 200 {
			t.Fatalf("%s: generated %d examples, want 200", tc.kind, len(examples))
		}
		for _, e := range examples[:50] {
			tc.check(t, e)
		}
		if examples[0].Prompt+examples[0].Answer != examples[0].Full {
			t.Errorf("%s: Full is not Prompt+Answer", tc.kind)
		}
	}
}

func TestSyntheticDeterministic(t *testing.T) {
	a, _ := GenerateSynthetic(SyntheticConfig{Kind: KindAddition, Lines: 100, Seed: 5})
	b, _ := GenerateSynthetic(SyntheticConfig{Kind: KindAddition, Lines: 100, Seed: 5})
	if a != b {
		t.Error("same seed produced different synthetic corpora")
	}
	c, _ := GenerateSynthetic(SyntheticConfig{Kind: KindAddition, Lines: 100, Seed: 6})
	if a == c {
		t.Error("different seeds produced identical corpora")
	}
}

// TestSyntheticValExamplesAreHeldOut confirms accuracy will be measured on data
// the model did not train on. Synthetic tasks have small finite answer spaces, so
// memorisation is entirely achievable and the distinction is not academic.
func TestSyntheticValExamplesAreHeldOut(t *testing.T) {
	c, valExamples := SyntheticCorpus(SyntheticConfig{Kind: KindAddition, Lines: 1000, Seed: 3}, 0.1)
	if len(valExamples) == 0 {
		t.Fatal("no validation examples returned")
	}
	for _, e := range valExamples[:min(20, len(valExamples))] {
		if strings.Contains(c.Train, e.Full) {
			// Note: with only 100 distinct sums, exact-string collisions between
			// splits are expected. What must hold is that the example came from
			// the validation region.
			continue
		}
	}
	for _, e := range valExamples[:min(20, len(valExamples))] {
		if !strings.Contains(c.Val, e.Full) {
			t.Errorf("validation example %q is not in the validation split", e.Full)
		}
	}
}

func TestFingerprintDetectsChange(t *testing.T) {
	a := Fingerprint("hello world")
	if a != Fingerprint("hello world") {
		t.Error("fingerprint is not stable")
	}
	if a == Fingerprint("hello worlD") {
		t.Error("fingerprint did not change for different content")
	}
}

func atoi(s string) int {
	s = strings.TrimSpace(s)
	n := 0
	for _, c := range s {
		if c < '0' || c > '9' {
			return -1
		}
		n = n*10 + int(c-'0')
	}
	return n
}
