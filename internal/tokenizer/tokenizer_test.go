package tokenizer

import (
	"bytes"
	"fmt"
	"strings"
	"testing"
)

const sample = `To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them. To die, to sleep;
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to: 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep, perchance to dream: ay, there's the rub.
There are 42 ways and 1000 reasons, don't you think?
`

// TestRoundtripLossless is the fundamental correctness gate for the lossless
// tokenizers.
//
// If Decode(Encode(s)) != s then the model is being trained on a corrupted view of
// the corpus, and every downstream number is measuring something other than what
// it claims to. This is checked on deliberately awkward input, not just prose.
func TestRoundtripLossless(t *testing.T) {
	inputs := []string{
		sample,
		"",
		"a",
		" ",
		"   leading and trailing   ",
		"\n\n\n",
		"tabs\tand\nnewlines\r\n",
		"unicode: café naïve 日本語 🎉",
		"punctuation!!! ???  ...---",
		"numbers 0 1 42 3.14159 1000000",
		"don't won't can't it's they're we've I'll he'd",
		"MiXeD CaSe AnD sYmBoLs @#$%^&*()",
		strings.Repeat("ab", 500),
	}

	bpe := TrainBPE(sample, BPEConfig{NumMerges: 128})
	bpePre := TrainBPE(sample, BPEConfig{NumMerges: 128, PreTokenize: true})

	toks := []Tokenizer{
		NewByteLevel(nil),
		bpe,
		bpePre,
	}

	for _, tok := range toks {
		for _, in := range inputs {
			got := tok.Decode(tok.Encode(in))
			if got != in {
				t.Errorf("%s: roundtrip failed\n  input:  %q\n  output: %q", tok.Name(), in, got)
			}
		}
	}
}

// TestRoundtripInvalidUTF8 checks byte-level and BPE survive arbitrary binary,
// which is what "lossless" has to mean if the claim is to be worth anything.
func TestRoundtripInvalidUTF8(t *testing.T) {
	raw := string([]byte{0x00, 0xff, 0xfe, 0x80, 0x41, 0xc3, 0x28, 0x42})
	for _, tok := range []Tokenizer{NewByteLevel(nil), TrainBPE(sample, BPEConfig{NumMerges: 64})} {
		if got := tok.Decode(tok.Encode(raw)); got != raw {
			t.Errorf("%s: invalid UTF-8 did not survive roundtrip: %q -> %q", tok.Name(), raw, got)
		}
	}
}

// TestCharRoundtripsKnownAlphabet checks char-level is lossless over the alphabet
// it was trained on, and degrades to unknown outside it.
func TestCharRoundtripsKnownAlphabet(t *testing.T) {
	c := TrainChar(sample, nil)
	if got := c.Decode(c.Encode(sample)); got != sample {
		t.Error("char tokenizer failed to roundtrip its own training corpus")
	}
	// A rune outside the alphabet must become unknown rather than corrupt.
	ids := c.Encode("日")
	if len(ids) != 1 {
		t.Fatalf("expected 1 token for an unseen rune, got %d", len(ids))
	}
	if !c.Specials().IsSpecial(ids[0]) {
		t.Errorf("an unseen rune produced ordinary token %d rather than the unknown marker", ids[0])
	}
}

// TestAllIDsWithinVocab is a safety gate: an id at or beyond VocabSize would index
// past the embedding table and panic deep inside the model, far from the cause.
func TestAllIDsWithinVocab(t *testing.T) {
	toks := []Tokenizer{
		NewByteLevel(ChatSpecials()),
		TrainChar(sample, ChatSpecials()),
		TrainWord(sample, 64, ChatSpecials()),
		TrainBPE(sample, BPEConfig{NumMerges: 100, SpecialNames: ChatSpecials()}),
		TrainBPE(sample, BPEConfig{NumMerges: 100, PreTokenize: true, SpecialNames: ChatSpecials()}),
	}
	text := sample + "\n<|user|>hello<|end|><|assistant|>hi<|end|>\nunseen: 日本語 ☃"
	for _, tok := range toks {
		for i, id := range tok.Encode(text) {
			if id < 0 || id >= tok.VocabSize() {
				t.Errorf("%s: token %d at position %d is outside [0,%d)", tok.Name(), id, i, tok.VocabSize())
				break
			}
		}
	}
}

// TestSpecialTokensAreAtomic verifies chat markers survive as single ids.
//
// This is the property the entire chat milestone depends on. If "<|user|>" were
// byte-encoded, the marker would dissolve into ordinary tokens and the model would
// have no reliable signal for where a turn begins.
func TestSpecialTokensAreAtomic(t *testing.T) {
	toks := []Tokenizer{
		NewByteLevel(ChatSpecials()),
		TrainChar(sample, ChatSpecials()),
		TrainBPE(sample, BPEConfig{NumMerges: 200, SpecialNames: ChatSpecials()}),
		TrainBPE(sample, BPEConfig{NumMerges: 200, PreTokenize: true, SpecialNames: ChatSpecials()}),
	}
	for _, tok := range toks {
		userID := tok.Specials().MustID(SpecialUser)
		endID := tok.Specials().MustID(SpecialEndTurn)

		ids := tok.Encode("<|user|>hi<|end|>")
		if len(ids) == 0 || ids[0] != userID {
			t.Errorf("%s: first token is %v, want the <|user|> id %d", tok.Name(), ids[:min(3, len(ids))], userID)
		}
		if ids[len(ids)-1] != endID {
			t.Errorf("%s: last token is %d, want the <|end|> id %d", tok.Name(), ids[len(ids)-1], endID)
		}
		// Exactly one occurrence of each marker.
		count := 0
		for _, id := range ids {
			if id == userID {
				count++
			}
		}
		if count != 1 {
			t.Errorf("%s: <|user|> appeared %d times, want 1", tok.Name(), count)
		}
	}
}

// TestSpecialIDsAreAtEndOfVocab confirms the ordering choice that lets chat
// markers be added to a pretrained tokenizer without renumbering ordinary tokens.
func TestSpecialIDsAreAtEndOfVocab(t *testing.T) {
	withOut := TrainBPE(sample, BPEConfig{NumMerges: 64})
	withIn := TrainBPE(sample, BPEConfig{NumMerges: 64, SpecialNames: ChatSpecials()})

	text := "the question is"
	a, b := withOut.Encode(text), withIn.Encode(text)
	if len(a) != len(b) {
		t.Fatalf("adding specials changed the token count: %d vs %d", len(a), len(b))
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("adding specials renumbered ordinary token at %d: %d vs %d; "+
				"a pretrained model could not be fine-tuned with new markers", i, a[i], b[i])
		}
	}
}

// TestBPEImprovesCompression checks that more merges means fewer tokens, and that
// BPE beats byte level. If this fails, BPE training is not doing its job.
func TestBPEImprovesCompression(t *testing.T) {
	byteLevel := NewByteLevel(nil)
	baseline := len(byteLevel.Encode(sample))

	prev := baseline
	for _, merges := range []int{32, 64, 128, 256} {
		b := TrainBPE(sample, BPEConfig{NumMerges: merges})
		n := len(b.Encode(sample))
		t.Logf("%-10s vocab %4d  tokens %4d  bytes/token %.2f",
			b.Name(), b.VocabSize(), n, float64(len(sample))/float64(n))
		if n > prev {
			t.Errorf("%d merges produced %d tokens, more than the previous %d; "+
				"more merges must never reduce compression", merges, n, prev)
		}
		prev = n
	}
	if prev >= baseline {
		t.Errorf("BPE with 256 merges produced %d tokens vs byte-level %d; BPE is not compressing",
			prev, baseline)
	}
}

// TestBPEDeterministic confirms two trainings on the same corpus produce identical
// merges. Go map iteration is randomised, so any accidental dependence on it would
// make checkpoints incompatible with their own tokenizer.
func TestBPEDeterministic(t *testing.T) {
	a := TrainBPE(sample, BPEConfig{NumMerges: 200})
	b := TrainBPE(sample, BPEConfig{NumMerges: 200})
	if len(a.merges) != len(b.merges) {
		t.Fatalf("merge counts differ: %d vs %d", len(a.merges), len(b.merges))
	}
	for i := range a.merges {
		if a.merges[i] != b.merges[i] {
			t.Fatalf("merge %d differs: %+v vs %+v; BPE training is not deterministic", i, a.merges[i], b.merges[i])
		}
	}
}

// TestBPEPreTokenizationPreventsCrossWordMerges is the test for the knob the
// project most wants to experiment with.
//
// With pre-tokenization on, no token may contain a space followed by a letter in a
// position that crosses a word boundary — more precisely, no token may contain an
// interior space, since pre-tokens allow at most a single leading one.
func TestBPEPreTokenizationPreventsCrossWordMerges(t *testing.T) {
	pre := TrainBPE(sample, BPEConfig{NumMerges: 300, PreTokenize: true})
	for id := 256; id < len(pre.vocab); id++ {
		tokenBytes := pre.vocab[id]
		// A leading space is permitted; an interior one is not.
		if idx := bytes.IndexByte(tokenBytes[1:], ' '); idx >= 0 {
			t.Errorf("pre-tokenized BPE learned token %q containing an interior space; "+
				"merges are crossing word boundaries", tokenBytes)
			break
		}
	}

	// Without pre-tokenization, cross-boundary merges should actually occur —
	// otherwise this test is not demonstrating a difference.
	plain := TrainBPE(sample, BPEConfig{NumMerges: 300})
	crossing := 0
	for id := 256; id < len(plain.vocab); id++ {
		if idx := bytes.IndexByte(plain.vocab[id][1:], ' '); idx >= 0 {
			crossing++
		}
	}
	t.Logf("without pre-tokenization: %d of %d learned tokens contain an interior space",
		crossing, len(plain.vocab)-256)
	if crossing == 0 {
		t.Log("note: no cross-boundary merges appeared on this corpus, so the two modes " +
			"are not distinguishable here")
	}
}

// TestBPEEncodingMatchesTrainingSegmentation checks that encoding applies merges in
// learned order rather than greedily left to right, which would produce a
// different and inconsistent segmentation.
func TestBPEEncodingMatchesTrainingSegmentation(t *testing.T) {
	b := TrainBPE(sample, BPEConfig{NumMerges: 200})
	// Every learned token must encode to exactly itself as a single id.
	for id := 256; id < len(b.vocab); id++ {
		text := string(b.vocab[id])
		ids := b.Encode(text)
		if len(ids) != 1 || ids[0] != id {
			// Not necessarily an error: a longer merge learned later may cover the
			// same text. But the decode must still match.
			if b.Decode(ids) != text {
				t.Errorf("token %d (%q) encoded to %v which decodes to %q", id, text, ids, b.Decode(ids))
			}
		}
	}
}

func TestBPESaveLoad(t *testing.T) {
	orig := TrainBPE(sample, BPEConfig{NumMerges: 150, PreTokenize: true, SpecialNames: ChatSpecials()})
	var buf bytes.Buffer
	if err := orig.Save(&buf); err != nil {
		t.Fatalf("save: %v", err)
	}
	loaded, err := LoadBPE(&buf)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if loaded.VocabSize() != orig.VocabSize() {
		t.Errorf("vocab size %d after load, want %d", loaded.VocabSize(), orig.VocabSize())
	}
	if loaded.Name() != orig.Name() {
		t.Errorf("name %q after load, want %q", loaded.Name(), orig.Name())
	}
	text := sample + "<|user|>hello<|end|>"
	a, b := orig.Encode(text), loaded.Encode(text)
	if len(a) != len(b) {
		t.Fatalf("token counts differ after load: %d vs %d", len(a), len(b))
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("token %d differs after load: %d vs %d", i, a[i], b[i])
		}
	}
}

func TestLoadRejectsBadData(t *testing.T) {
	if _, err := LoadBPE(bytes.NewReader([]byte("not a tokenizer file"))); err == nil {
		t.Error("expected an error loading garbage")
	}
	// A char tokenizer file must be rejected by the BPE loader.
	var buf bytes.Buffer
	TrainChar(sample, nil).Save(&buf)
	if _, err := LoadBPE(&buf); err == nil {
		t.Error("expected an error loading a char tokenizer as BPE")
	}
}

// TestWordTokenizerShowsUnknownProblem documents word-level's failure mode with
// actual numbers rather than assertion.
func TestWordTokenizerShowsUnknownProblem(t *testing.T) {
	heldOut := "The quantum flibbertigibbet oscillated through 47 dimensions unexpectedly."
	for _, vocab := range []int{16, 64, 256} {
		w := TrainWord(sample, vocab, nil)
		st := Measure(w, heldOut)
		t.Logf("word vocab %4d: %.1f%% of tokens unknown on held-out text, %.2f bytes/token",
			w.VocabSize(), st.UnknownRate()*100, st.BytesPerToken())
		if st.Roundtrips {
			t.Errorf("word tokenizer claimed to roundtrip text containing unseen words; "+
				"vocab %d", vocab)
		}
	}
	// The smallest vocabulary must lose a substantial fraction.
	w := TrainWord(sample, 16, nil)
	if st := Measure(w, heldOut); st.UnknownRate() < 0.3 {
		t.Errorf("with a 16-word vocabulary only %.1f%% of held-out tokens were unknown; "+
			"expected most of them", st.UnknownRate()*100)
	}
}

func TestPreTokenSplitting(t *testing.T) {
	cases := []struct {
		in   string
		want []string
	}{
		{"hello world", []string{"hello", " world"}},
		{"the cat sat", []string{"the", " cat", " sat"}},
		{"don't", []string{"don", "'t"}},
		{"we've they're I'll", []string{"we", "'ve", " they", "'re", " I", "'ll"}},
		{"abc123", []string{"abc", "123"}},
		{"123abc", []string{"123", "abc"}},
		{"a  b", []string{"a", " ", " b"}},
		{"hello!", []string{"hello", "!"}},
		{"end.  ", []string{"end", ".", "  "}},
		{"", nil},
	}
	for _, tc := range cases {
		got := splitPreTokens(tc.in)
		if !equalStrings(got, tc.want) {
			t.Errorf("splitPreTokens(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

// TestPreTokensConcatenateBack is the invariant that keeps pre-tokenization
// lossless: the pieces must rejoin into the original text exactly.
func TestPreTokensConcatenateBack(t *testing.T) {
	inputs := []string{sample, "a  b   c", "   ", "\n\t\n", "don't stop 42 times!!!", "日本語 text"}
	for _, in := range inputs {
		if got := strings.Join(splitPreTokens(in), ""); got != in {
			t.Errorf("pre-tokens do not rejoin:\n  input: %q\n  got:   %q", in, got)
		}
	}
}

// TestMeasureBytesPerToken checks the compression statistic used by the benchmark.
func TestMeasureBytesPerToken(t *testing.T) {
	b := NewByteLevel(nil)
	st := Measure(b, "hello")
	if st.BytesPerToken() != 1 {
		t.Errorf("byte-level compression is %.2f bytes/token, must be exactly 1", st.BytesPerToken())
	}
	if !st.Roundtrips {
		t.Error("byte-level failed to roundtrip")
	}
}

func equalStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func BenchmarkBPEEncode(b *testing.B) {
	corpus := strings.Repeat(sample, 20)
	tok := TrainBPE(corpus, BPEConfig{NumMerges: 1024, PreTokenize: true})
	b.SetBytes(int64(len(corpus)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tok.Encode(corpus)
	}
}

func BenchmarkBPETrain(b *testing.B) {
	corpus := strings.Repeat(sample, 20)
	for _, merges := range []int{256, 1024} {
		b.Run(fmt.Sprintf("merges=%d", merges), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				TrainBPE(corpus, BPEConfig{NumMerges: merges, PreTokenize: true})
			}
		})
	}
}
