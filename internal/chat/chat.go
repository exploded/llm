// Package chat turns a base completion model into a conversational one.
//
// This is the stage every real chat model goes through, and it is worth being
// precise about what it does. A base language model trained on prose does
// *completion*: given "What is 2+2?" it will happily continue with more questions,
// because that is what its training data looks like. Turn-taking is not something
// it picks up from ordinary text — it is a separate, supervised stage.
//
// Three things are needed, and all three are easy to get subtly wrong:
//
//  1. A chat template that renders a conversation into a token sequence, with
//     reserved markers the model can learn to recognise.
//  2. A fine-tuning pass whose loss is masked to the assistant's turns only.
//  3. End-of-turn handling so generation stops rather than fabricating the user's
//     next message.
package chat

import (
	"fmt"
	"strings"

	"github.com/exploded/llm/internal/autograd"
	"github.com/exploded/llm/internal/tokenizer"
)

// Role identifies who is speaking.
type Role string

const (
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
)

// Message is one turn.
type Message struct {
	Role Role
	Text string
}

// Conversation is an ordered sequence of turns.
type Conversation []Message

// Template renders conversations to token sequences.
type Template struct {
	tok tokenizer.Tokenizer

	userID      int
	assistantID int
	endID       int
}

// NewTemplate creates a chat template over a tokenizer that reserves the chat
// special tokens.
func NewTemplate(tok tokenizer.Tokenizer) (*Template, error) {
	sp := tok.Specials()
	u, ok1 := sp.ID(tokenizer.SpecialUser)
	a, ok2 := sp.ID(tokenizer.SpecialAssistant)
	e, ok3 := sp.ID(tokenizer.SpecialEndTurn)
	if !ok1 || !ok2 || !ok3 {
		return nil, fmt.Errorf("chat: tokenizer %q does not reserve the chat special tokens; "+
			"train it with the chat specials enabled", tok.Name())
	}
	return &Template{tok: tok, userID: u, assistantID: a, endID: e}, nil
}

// EndID is the end-of-turn token, which generation must stop at.
func (t *Template) EndID() int { return t.endID }

// AssistantID is the marker that opens an assistant turn.
func (t *Template) AssistantID() int { return t.assistantID }

// Render converts a conversation into tokens and a parallel loss mask.
//
// The returned targets are the next-token labels, with every position that is not
// part of an assistant turn set to autograd.IgnoreIndex.
//
// # Why the mask matters
//
// Training on the user's turns teaches the model to generate plausible user
// messages — which it will then do, mid-reply, because nothing in its training
// said otherwise. The result is a model that answers and then invents the next
// question. Masking to assistant spans only is what confines the learning to the
// half of the conversation the model is supposed to produce.
//
// The boundary is the subtle part. The assistant's *marker* is included in the
// loss, because predicting "an assistant turn starts here" is exactly what the
// model must learn to do after a user turn ends. The user's content is excluded.
// An off-by-one either way is invisible in the loss curve, which is why
// TestMaskCoversExactlyAssistantSpans checks the alignment directly.
func (t *Template) Render(conv Conversation, addGenerationPrompt bool) (inputs, targets []int) {
	var ids []int
	var trainable []bool

	mark := func(id int, learn bool) {
		ids = append(ids, id)
		trainable = append(trainable, learn)
	}
	markText := func(s string, learn bool) {
		for _, id := range t.tok.Encode(s) {
			mark(id, learn)
		}
	}

	for _, m := range conv {
		switch m.Role {
		case RoleUser:
			// The user marker and content are context, not targets.
			mark(t.userID, false)
			markText(m.Text, false)
			mark(t.endID, false)
		case RoleAssistant:
			// The assistant marker IS learned: the model must know that an
			// assistant turn follows a user turn.
			mark(t.assistantID, true)
			markText(m.Text, true)
			mark(t.endID, true)
		default:
			panic(fmt.Sprintf("chat: unknown role %q", m.Role))
		}
	}

	if addGenerationPrompt {
		// At inference the prompt ends with the assistant marker, so the model
		// continues as the assistant rather than deciding for itself who speaks.
		mark(t.assistantID, false)
	}

	if len(ids) < 2 {
		return ids, nil
	}

	// Next-token targets: input[i] predicts ids[i+1]. A position is scored only if
	// the token being *predicted* is trainable.
	inputs = ids[:len(ids)-1]
	targets = make([]int, len(inputs))
	for i := range targets {
		if trainable[i+1] {
			targets[i] = ids[i+1]
		} else {
			targets[i] = autograd.IgnoreIndex
		}
	}
	return inputs, targets
}

// RenderPrompt renders a conversation for generation, ending with the assistant
// marker so the model continues as the assistant.
func (t *Template) RenderPrompt(conv Conversation) []int {
	ids, _ := t.Render(conv, true)
	// Render drops the final token to build targets; for a prompt we want all of
	// them, so re-render without the shift.
	var out []int
	for _, m := range conv {
		switch m.Role {
		case RoleUser:
			out = append(out, t.userID)
			out = append(out, t.tok.Encode(m.Text)...)
			out = append(out, t.endID)
		case RoleAssistant:
			out = append(out, t.assistantID)
			out = append(out, t.tok.Encode(m.Text)...)
			out = append(out, t.endID)
		}
	}
	out = append(out, t.assistantID)
	_ = ids
	return out
}

// Decode renders tokens back to readable text, showing markers explicitly so a
// malformed conversation is visible rather than silently confusing.
func (t *Template) Decode(ids []int) string {
	var sb strings.Builder
	for _, id := range ids {
		switch id {
		case t.userID:
			sb.WriteString("\n[user] ")
		case t.assistantID:
			sb.WriteString("\n[assistant] ")
		case t.endID:
			sb.WriteString(" [end]")
		default:
			sb.WriteString(t.tok.Decode([]int{id}))
		}
	}
	return sb.String()
}

// TrimToWindow keeps the most recent turns that fit in the context window.
//
// Two rules, both load-bearing:
//
// **Drop whole turns, never truncate tokens.** A conversation cut mid-message
// leaves the model reading a fragment with no marker structure, and it responds to
// the fragment rather than to the question.
//
// **The result must begin with a user turn.** Dropping one message at a time can
// leave a conversation starting with an assistant reply, which is a malformed
// prompt: the model is being shown an answer with no question and asked to
// continue. It will produce something, and that something will be conditioned on
// nothing. So the start advances to the next user turn rather than stopping at
// whichever message happens to fit.
func TrimToWindow(t *Template, conv Conversation, maxTokens int) Conversation {
	for start := 0; start < len(conv); start++ {
		if conv[start].Role != RoleUser {
			continue
		}
		if len(t.RenderPrompt(conv[start:])) <= maxTokens {
			return conv[start:]
		}
	}
	// Not even the final exchange fits. Return the last user turn on its own; the
	// caller's context clipping handles any remaining overflow, and a lone question
	// is at least a well-formed prompt.
	for i := len(conv) - 1; i >= 0; i-- {
		if conv[i].Role == RoleUser {
			return conv[i:]
		}
	}
	return conv
}
