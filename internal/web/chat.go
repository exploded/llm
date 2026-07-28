package web

import (
	"fmt"
	"html"
	"net/http"
	"strings"

	"github.com/exploded/llm/internal/chat"
	"github.com/exploded/llm/internal/sample"
	"github.com/exploded/llm/internal/sft"
	"github.com/exploded/llm/internal/train"
)

type chatPageData struct {
	dashboardData
	ChatReady    bool
	SFT          sft.Spec
	SFTPanelHTML string
}

// EnableChat attaches a chat template, turning on the /chat page.
//
// Separate from Options because chat is only available once a model has been
// fine-tuned with the chat special tokens. A base model rendered into the chat UI
// would produce confusing output — it would continue the conversation as both
// parties — so the page states plainly that it is unavailable rather than pretending.
func (s *Server) EnableChat(t *chat.Template) {
	s.mu.Lock()
	s.chatTmpl = t
	s.mu.Unlock()
}

func (s *Server) handleChatPage(w http.ResponseWriter, r *http.Request) {
	s.mu.RLock()
	ready := s.chatTmpl != nil
	s.mu.RUnlock()

	// The form remembers the last spec that was submitted, so a failed run can be
	// adjusted and resubmitted rather than retyped.
	s.sft.mu.RLock()
	spec := s.sft.spec
	s.sft.mu.RUnlock()
	if spec.SFTSteps == 0 {
		spec = sft.Default()
	}

	s.render(w, "chat.html", chatPageData{
		dashboardData: s.baseData("chat", "Chat"),
		ChatReady:     ready,
		SFT:           spec,
		SFTPanelHTML:  s.sftPanel(nil),
	})
}

func (s *Server) handleChatSend(w http.ResponseWriter, r *http.Request) {
	s.mu.RLock()
	tmpl := s.chatTmpl
	s.mu.RUnlock()
	opts := s.snapshotOpts()

	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	if tmpl == nil || opts.Model == nil || opts.Tokenizer == nil {
		fmt.Fprint(w, `<p class="error">No chat model is loaded.</p>`)
		return
	}

	msg := strings.TrimSpace(r.FormValue("message"))
	if msg == "" {
		return
	}
	temperature := float32(formFloat(r, "temperature", 0.3))

	// History is carried in the form rather than kept server-side, so multiple
	// browser tabs do not share one conversation.
	history := parseHistory(r.FormValue("history"))
	history = append(history, chat.Message{Role: chat.RoleUser, Text: msg})

	// Trim whole turns, not tokens: a conversation cut mid-message leaves the
	// model reading a fragment with no marker structure.
	history = chat.TrimToWindow(tmpl, history, opts.Model.Cfg.BlockSize-64)

	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "streaming unsupported", http.StatusInternalServerError)
		return
	}

	// Re-render the whole log so the transcript stays consistent.
	for _, m := range history {
		class := "chat-bot"
		if m.Role == chat.RoleUser {
			class = "chat-user"
		}
		fmt.Fprintf(w, `<div class="chat-msg %s">%s</div>`, class, html.EscapeString(m.Text))
	}
	fmt.Fprint(w, `<div class="chat-msg chat-bot" id="reply">`)
	flusher.Flush()

	promptIDs := tmpl.RenderPrompt(history)
	prompt := opts.Tokenizer.Decode(promptIDs)

	var reply strings.Builder
	train.Stream(opts.Model, opts.Tokenizer, train.GenerateConfig{
		Prompt:    prompt,
		MaxTokens: 120,
		UseCache:  true,
		// Stopping at the end-of-turn marker is what keeps the model from
		// fabricating the user's next message. Without it, a chat model trained on
		// multi-turn data will happily continue the conversation on both sides.
		StopAt: []int{tmpl.EndID()},
		Sampling: sample.Config{
			Temperature:   temperature,
			TopK:          40,
			TopP:          0.95,
			RepeatPenalty: 1.1,
			RepeatWindow:  48,
			Seed:          uint64(len(history)),
		},
	}, func(piece string, id int) bool {
		select {
		case <-r.Context().Done():
			return false
		default:
		}
		reply.WriteString(piece)
		fmt.Fprint(w, html.EscapeString(piece))
		flusher.Flush()
		return true
	})
	fmt.Fprint(w, `</div>`)

	history = append(history, chat.Message{Role: chat.RoleAssistant, Text: strings.TrimSpace(reply.String())})
	fmt.Fprintf(w, `<script>document.getElementById('history').value=%q;`+
		`document.querySelector('input[name=message]').value='';`+
		`document.getElementById('log').scrollTop=1e9;</script>`, encodeHistory(history))
	flusher.Flush()
}

// History is encoded as a simple delimited string. Roles and text are separated by
// characters that cannot appear in the tokenizer's output, so no escaping is
// needed.
const (
	histFieldSep = "\x1f"
	histRecSep   = "\x1e"
)

func encodeHistory(h []chat.Message) string {
	var parts []string
	for _, m := range h {
		parts = append(parts, string(m.Role)+histFieldSep+m.Text)
	}
	return strings.Join(parts, histRecSep)
}

func parseHistory(s string) []chat.Message {
	if s == "" {
		return nil
	}
	var out []chat.Message
	for _, rec := range strings.Split(s, histRecSep) {
		f := strings.SplitN(rec, histFieldSep, 2)
		if len(f) != 2 {
			continue
		}
		out = append(out, chat.Message{Role: chat.Role(f[0]), Text: f[1]})
	}
	return out
}
