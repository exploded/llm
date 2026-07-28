package tokenizer

import (
	"bytes"
	"testing"
)

// TestLoadRoundTrip is the guarantee the checkpoint system rests on: a tokenizer
// saved beside a model must come back with identical ids. Testing Encode output
// rather than struct equality is deliberate — the ids are the only thing that has
// to survive, and they are what makes a checkpoint meaningful.
func TestLoadRoundTrip(t *testing.T) {
	const corpus = "the quick brown fox jumps over the lazy dog\nthe dog sleeps\n"
	const probe = "the lazy fox\n"

	cases := []struct {
		name string
		tok  Tokenizer
	}{
		{"byte", NewByteLevel(nil)},
		{"char", TrainChar(corpus, nil)},
		{"word", TrainWord(corpus, 16, nil)},
		{"bpe", TrainBPE(corpus, BPEConfig{NumMerges: 24, PreTokenize: true})},
		{"char-chat", TrainChar(corpus, ChatSpecials())},
		{"bpe-chat", TrainBPE(corpus, BPEConfig{NumMerges: 16, SpecialNames: ChatSpecials()})},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var buf bytes.Buffer
			if err := tc.tok.Save(&buf); err != nil {
				t.Fatalf("Save: %v", err)
			}
			got, err := Load(&buf)
			if err != nil {
				t.Fatalf("Load: %v", err)
			}

			if got.Name() != tc.tok.Name() {
				t.Errorf("Name = %q, want %q", got.Name(), tc.tok.Name())
			}
			// Vocabulary size is what the model's embedding table was built around;
			// a mismatch here makes the checkpoint unloadable rather than merely wrong.
			if got.VocabSize() != tc.tok.VocabSize() {
				t.Errorf("VocabSize = %d, want %d", got.VocabSize(), tc.tok.VocabSize())
			}

			want := tc.tok.Encode(probe)
			gotIDs := got.Encode(probe)
			if len(gotIDs) != len(want) {
				t.Fatalf("Encode gave %d ids, want %d", len(gotIDs), len(want))
			}
			for i := range want {
				if gotIDs[i] != want[i] {
					t.Fatalf("Encode[%d] = %d, want %d", i, gotIDs[i], want[i])
				}
			}
			if got.Decode(gotIDs) != tc.tok.Decode(want) {
				t.Errorf("Decode = %q, want %q", got.Decode(gotIDs), tc.tok.Decode(want))
			}

			// Special ids must survive too: the chat template addresses turns by
			// these, so a shifted id silently breaks turn-taking rather than failing.
			for _, name := range tc.tok.Specials().Names() {
				wantID, _ := tc.tok.Specials().ID(name)
				gotID, ok := got.Specials().ID(name)
				if !ok || gotID != wantID {
					t.Errorf("special %q = %d (present %v), want %d", name, gotID, ok, wantID)
				}
			}
		})
	}
}

func TestLoadRejectsGarbage(t *testing.T) {
	if _, err := Load(bytes.NewReader([]byte("not a tokenizer file"))); err == nil {
		t.Fatal("Load accepted a non-tokenizer file")
	}
}
