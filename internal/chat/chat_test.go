package chat

import (
	"strings"
	"testing"

	"github.com/exploded/llm/internal/autograd"
	"github.com/exploded/llm/internal/tokenizer"
)

func testTemplate(t *testing.T) (*Template, tokenizer.Tokenizer) {
	t.Helper()
	convs, _ := GenerateCorpus(200, 1)
	tok := tokenizer.TrainBPE(CorpusText(convs), tokenizer.BPEConfig{
		NumMerges: 128, PreTokenize: true, SpecialNames: tokenizer.ChatSpecials(),
	})
	tmpl, err := NewTemplate(tok)
	if err != nil {
		t.Fatalf("building template: %v", err)
	}
	return tmpl, tok
}

// TestMaskCoversExactlyAssistantSpans is correctness gate #8 and the reason the
// loss mask gets its own test rather than being trusted.
//
// Training on the user's turns teaches the model to generate plausible user
// messages, which it will then do mid-reply — answering and then inventing the next
// question. The failure is invisible in the loss curve, so the alignment has to be
// asserted directly.
func TestMaskCoversExactlyAssistantSpans(t *testing.T) {
	tmpl, tok := testTemplate(t)

	conv := Conversation{
		{Role: RoleUser, Text: "what colour is the cat?"},
		{Role: RoleAssistant, Text: "the cat is grey."},
		{Role: RoleUser, Text: "and the dog?"},
		{Role: RoleAssistant, Text: "the dog is brown."},
	}
	inputs, targets := tmpl.Render(conv, false)

	if len(inputs) != len(targets) {
		t.Fatalf("inputs %d, targets %d", len(inputs), len(targets))
	}

	userID := tok.Specials().MustID(tokenizer.SpecialUser)
	assistantID := tok.Specials().MustID(tokenizer.SpecialAssistant)
	endID := tok.Specials().MustID(tokenizer.SpecialEndTurn)

	// Walk the sequence tracking whose turn each position belongs to, and check
	// the mask against it independently of how Render computed it.
	inAssistant := false
	scored, masked := 0, 0
	for i, target := range targets {
		// The token being predicted is ids[i+1], which equals targets[i] when
		// scored. Determine the speaker from the input stream.
		if inputs[i] == assistantID {
			inAssistant = true
		} else if inputs[i] == userID {
			inAssistant = false
		}

		isScored := target != autograd.IgnoreIndex
		if isScored {
			scored++
		} else {
			masked++
		}

		// Everything inside an assistant turn (including its closing end marker)
		// must be scored; everything inside a user turn must not.
		if inAssistant && inputs[i] != endID {
			if !isScored {
				t.Errorf("position %d is inside an assistant turn but is masked out", i)
			}
		}
		if !inAssistant && inputs[i] == userID {
			if isScored && targets[i] != assistantID {
				t.Errorf("position %d predicts user content (target %d) but is scored", i, targets[i])
			}
		}
	}

	if scored == 0 {
		t.Fatal("no positions are scored; the mask is inverted or the render is broken")
	}
	if masked == 0 {
		t.Fatal("every position is scored; the mask is not being applied and the model " +
			"would be trained to produce the user's turns")
	}
	t.Logf("%d scored, %d masked (%.0f%% scored)", scored, masked,
		100*float64(scored)/float64(scored+masked))
}

// TestAssistantMarkerIsLearned checks the boundary case that is easiest to get
// wrong by one position.
//
// The assistant's opening marker must be *scored*: predicting "an assistant turn
// starts here" after a user turn ends is precisely the behaviour SFT is meant to
// teach. Excluding it would leave the model unsure when to start speaking.
func TestAssistantMarkerIsLearned(t *testing.T) {
	tmpl, tok := testTemplate(t)
	conv := Conversation{
		{Role: RoleUser, Text: "hi"},
		{Role: RoleAssistant, Text: "hello."},
	}
	_, targets := tmpl.Render(conv, false)
	assistantID := tok.Specials().MustID(tokenizer.SpecialAssistant)

	found := false
	for _, target := range targets {
		if target == assistantID {
			found = true
			break
		}
	}
	if !found {
		t.Error("the assistant marker never appears as a scored target; the model would " +
			"not learn when to begin its turn")
	}
}

// TestUserContentIsNeverATarget is the complementary check.
func TestUserContentIsNeverATarget(t *testing.T) {
	tmpl, tok := testTemplate(t)

	// A question containing a distinctive word that does not appear in any answer.
	const marker = "zzzqqq"
	conv := Conversation{
		{Role: RoleUser, Text: "what about " + marker + "?"},
		{Role: RoleAssistant, Text: "the cat is grey."},
	}
	_, targets := tmpl.Render(conv, false)

	markerIDs := map[int]bool{}
	for _, id := range tok.Encode(marker) {
		markerIDs[id] = true
	}
	for i, target := range targets {
		if target != autograd.IgnoreIndex && markerIDs[target] {
			t.Errorf("position %d has a user-content token (%d) as a scored target; "+
				"the model is being trained to generate the user's words", i, target)
		}
	}
}

func TestRenderPromptEndsWithAssistantMarker(t *testing.T) {
	tmpl, tok := testTemplate(t)
	ids := tmpl.RenderPrompt(Conversation{{Role: RoleUser, Text: "hello"}})
	if len(ids) == 0 {
		t.Fatal("empty prompt")
	}
	want := tok.Specials().MustID(tokenizer.SpecialAssistant)
	if ids[len(ids)-1] != want {
		t.Errorf("prompt ends with token %d, want the assistant marker %d; without it the "+
			"model decides for itself who speaks next", ids[len(ids)-1], want)
	}
}

func TestTemplateRequiresChatSpecials(t *testing.T) {
	// A tokenizer without the chat markers must be rejected with a clear message
	// rather than producing a template whose markers silently do not exist.
	tok := tokenizer.NewByteLevel(nil)
	if _, err := NewTemplate(tok); err == nil {
		t.Error("expected an error for a tokenizer without the chat special tokens")
	}
}

func TestTrimToWindowKeepsWholeTurns(t *testing.T) {
	tmpl, _ := testTemplate(t)
	var conv Conversation
	for i := 0; i < 30; i++ {
		conv = append(conv,
			Message{Role: RoleUser, Text: "what colour is the cat?"},
			Message{Role: RoleAssistant, Text: "the cat is grey."},
		)
	}
	trimmed := TrimToWindow(tmpl, conv, 128)
	if len(trimmed) == 0 {
		t.Fatal("trimming removed everything")
	}
	if len(trimmed) >= len(conv) {
		t.Error("trimming removed nothing from a conversation far longer than the window")
	}
	if n := len(tmpl.RenderPrompt(trimmed)); n > 128 {
		t.Errorf("trimmed conversation still renders to %d tokens, over the 128 limit", n)
	}
	// Turns must remain intact: the trimmed conversation should still alternate.
	for i, m := range trimmed {
		wantRole := RoleUser
		if i%2 == 1 {
			wantRole = RoleAssistant
		}
		if m.Role != wantRole {
			t.Errorf("turn %d has role %q, want %q; trimming broke the alternation", i, m.Role, wantRole)
		}
	}
}

func TestCorpusFactsAreConsistent(t *testing.T) {
	convs, evalQs := GenerateCorpus(500, 3)
	if len(convs) != 500 {
		t.Errorf("generated %d conversations, want 500", len(convs))
	}
	if len(evalQs) == 0 {
		t.Fatal("no evaluation questions")
	}
	// Every conversation must alternate user/assistant.
	for i, c := range convs[:50] {
		for j, m := range c {
			want := RoleUser
			if j%2 == 1 {
				want = RoleAssistant
			}
			if m.Role != want {
				t.Fatalf("conversation %d turn %d has role %q, want %q", i, j, m.Role, want)
			}
		}
	}
	// The evaluation matcher must accept a correct answer and reject a wrong one.
	q := evalQs[0]
	if !q.Matches("the answer is " + q.Accept[0]) {
		t.Errorf("matcher rejected a correct answer containing %q", q.Accept[0])
	}
	if q.Matches("completely unrelated text") {
		t.Error("matcher accepted an unrelated answer")
	}
}

func TestGenerateCorpusDeterministic(t *testing.T) {
	a, _ := GenerateCorpus(100, 9)
	b, _ := GenerateCorpus(100, 9)
	if CorpusText(a) != CorpusText(b) {
		t.Error("same seed produced different corpora")
	}
	c, _ := GenerateCorpus(100, 10)
	if CorpusText(a) == CorpusText(c) {
		t.Error("different seeds produced identical corpora")
	}
}

func TestDecodeShowsMarkers(t *testing.T) {
	tmpl, _ := testTemplate(t)
	conv := Conversation{
		{Role: RoleUser, Text: "hi"},
		{Role: RoleAssistant, Text: "hello."},
	}
	ids := tmpl.RenderPrompt(conv)
	out := tmpl.Decode(ids)
	for _, want := range []string{"[user]", "[assistant]"} {
		if !strings.Contains(out, want) {
			t.Errorf("decoded conversation missing %q:\n%s", want, out)
		}
	}
}
