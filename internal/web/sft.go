package web

import (
	"context"
	"fmt"
	"html"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/exploded/llm/internal/ckpt"
	"github.com/exploded/llm/internal/runner"
	"github.com/exploded/llm/internal/sft"
)

// Fine-tuning, driven from the chat page.
//
// It lives there rather than on a page of its own because the chat page is where
// the absence is felt: it is the one page that needs a model no other page can
// produce, and before this it said "no chat model is loaded" with no way to fix
// that from the browser. Putting the button next to the message makes the page
// self-sufficient.

// sftState is the extra state a fine-tuning job carries beyond the shared run
// slot: which stage it is in, and what it found out at the end.
type sftState struct {
	mu     sync.RWMutex
	stage  string
	result *sft.Result
	spec   sft.Spec
}

func (s *Server) handleSFTStart(w http.ResponseWriter, r *http.Request) {
	spec := sft.Spec{
		Conversations: formInt(r, "conversations", 6000),
		PretrainSteps: formInt(r, "pretrainsteps", 1500),
		SFTSteps:      formInt(r, "steps", 2000),
		Batch:         formInt(r, "batch", 16),
		NLayer:        formInt(r, "layers", 4),
		NHead:         formInt(r, "heads", 4),
		NEmbd:         formInt(r, "embd", 128),
		Context:       formInt(r, "context", 128),
		Merges:        formInt(r, "merges", 512),
		PretrainLR:    formFloat(r, "pretrainlr", 1e-3),
		SFTLR:         formFloat(r, "lr", 2e-4),
		Seed:          uint64(formInt(r, "seed", 1)),
	}
	save := strings.TrimSpace(r.FormValue("save"))

	err := s.startSFT(spec, save)
	s.sftFragment(w, err)
}

// startSFT builds the run and launches it in the shared job slot.
//
// Validation and construction happen before the slot is claimed, so a bad form
// cannot stop a training run that was going perfectly well.
func (s *Server) startSFT(spec sft.Spec, saveAs string) error {
	if !s.CanRun() {
		return fmt.Errorf("this dashboard cannot start its own runs")
	}
	if err := spec.Validate(); err != nil {
		return err
	}
	if saveAs != "" {
		if _, err := ckpt.SafeName(saveAs); err != nil {
			return err
		}
	}

	build, err := sft.New(spec)
	if err != nil {
		return err
	}

	s.sft.mu.Lock()
	s.sft.stage, s.sft.result, s.sft.spec = "building", nil, spec
	s.sft.mu.Unlock()

	return s.startJob(JobSFT, "fine-tuning a chat model", runner.Spec{Corpus: "dialogue"},
		func(ctx context.Context, gen uint64) {
			// The base model goes live immediately, so the playground shows it
			// learning during stage 1 rather than staying empty until the end.
			s.installSFTModel(gen, build)

			s.setRunState(gen, StateRunning)
			res, err := build.Run(ctx, observerFor{s: s, gen: gen}, func(stage string) {
				s.sft.mu.Lock()
				s.sft.stage = stage
				s.sft.mu.Unlock()
				s.broadcastStatus()
			})

			s.sft.mu.Lock()
			s.sft.stage = ""
			if err == nil {
				s.sft.result = &res
			}
			s.sft.mu.Unlock()

			switch {
			case err == context.Canceled || ctx.Err() != nil:
				s.finish(gen, StateStopped, "")
				return
			case err != nil:
				s.finish(gen, StateFailed, err.Error())
				return
			}

			// The template is attached only now. Turning the chat page on earlier
			// would render a chat UI over a model that has not yet learned to stop,
			// which answers as both parties and reads as a broken page.
			s.EnableChat(build.Template)

			if saveAs != "" {
				if err := s.saveSFT(build, saveAs, res); err != nil {
					s.finish(gen, StateFailed, "training succeeded but saving failed: "+err.Error())
					return
				}
			}
			s.finish(gen, StateFinished, "")
		})
}

func (s *Server) saveSFT(build *sft.Build, saveAs string, res sft.Result) error {
	name, err := ckpt.SafeName(saveAs)
	if err != nil {
		return err
	}
	meta := ckpt.Meta{
		Config:        build.Config,
		TokenizerName: build.Tok.Name(),
		Step:          build.Spec.PretrainSteps + build.Spec.SFTSteps,
		Elapsed:       res.Elapsed.Seconds(),
	}
	return ckpt.SaveBundle(s.CheckpointDir()+"/"+name, build.Model, nil, build.Tok, meta)
}

// installSFTModel makes the fine-tuning model live if this job still owns the slot.
func (s *Server) installSFTModel(gen uint64, build *sft.Build) {
	s.runMu.Lock()
	if s.run.gen != gen {
		s.runMu.Unlock()
		return
	}
	s.opts.Model = build.Model
	s.opts.Tokenizer = build.Tok
	s.opts.Corpus = build.Corpus
	s.opts.Config = build.Config
	s.built = nil
	s.loadedCkpt = ""
	s.runMu.Unlock()

	// Detached until stage 2 finishes; see the comment at the call site.
	s.mu.Lock()
	s.chatTmpl = nil
	s.mu.Unlock()
}

// setRunState moves a job from building to running without disturbing anything
// else about the slot.
func (s *Server) setRunState(gen uint64, state string) {
	s.runMu.Lock()
	if s.run.gen == gen && s.run.state == StateBuilding {
		s.run.state = state
	}
	s.runMu.Unlock()
	s.broadcastStatus()
}

func (s *Server) handleSFTStatus(w http.ResponseWriter, r *http.Request) {
	s.sftFragment(w, nil)
}

func (s *Server) sftFragment(w http.ResponseWriter, actionErr error) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	fmt.Fprint(w, s.sftPanel(actionErr))
}

func (s *Server) sftPanel(actionErr error) string {
	st := s.Status()
	s.sft.mu.RLock()
	stage, result := s.sft.stage, s.sft.result
	s.sft.mu.RUnlock()

	var b strings.Builder
	if actionErr != nil {
		fmt.Fprintf(&b, `<div class="run-status bad"><b>Cannot start:</b> %s</div>`,
			html.EscapeString(actionErr.Error()))
	}

	switch {
	case st.Active && st.Kind == JobSFT:
		p := s.latestProgress()
		label := stage
		if label == "" {
			label = "starting"
		}
		fmt.Fprintf(&b, `<div class="run-status busy" hx-get="/chat/status" hx-trigger="load delay:1s" hx-target="#sftpanel">`+
			`<span class="run-dot"></span><b>%s</b>`, html.EscapeString(label))
		if p.TotalSteps > 0 {
			fmt.Fprintf(&b, ` — step %d of %d, loss %.4f`, p.Step, p.TotalSteps, p.TrainLoss)
		}
		fmt.Fprintf(&b, ` <span class="muted">(%s)</span>`, shortDur(st.Elapsed))
		b.WriteString(`<button class="linkish" hx-post="/run/stop" hx-target="#sftpanel">stop</button></div>`)

	case st.Kind == JobSFT && st.State == StateFailed:
		fmt.Fprintf(&b, `<div class="run-status bad"><b>Fine-tuning failed:</b> %s</div>`,
			html.EscapeString(st.Err))

	case st.Busy(JobSFT):
		fmt.Fprintf(&b, `<div class="run-status"><span class="run-dot"></span>`+
			`A %s job is running. Fine-tuning needs the same CPU, so stop it first.</div>`,
			html.EscapeString(st.Kind))
	}

	if result != nil {
		b.WriteString(renderSFTResult(*result))
	}
	return b.String()
}

func renderSFTResult(res sft.Result) string {
	var b strings.Builder
	b.WriteString(`<div class="panel" style="margin-top:14px"><h2>Fine-tuning result</h2>`)

	b.WriteString(`<div class="stats">`)
	fmt.Fprintf(&b, `<div class="stat"><div class="label">held-out accuracy</div>`+
		`<div class="value">%.1f%%</div><div class="note">%d of %d exactly correct</div></div>`,
		res.Accuracy.Percent(), res.Accuracy.Correct, res.Accuracy.Total)
	fmt.Fprintf(&b, `<div class="stat"><div class="label">loss mask</div>`+
		`<div class="value">%.1f%%</div><div class="note">of positions scored; the rest are user turns</div></div>`,
		res.Mask.Percent)
	fmt.Fprintf(&b, `<div class="stat"><div class="label">examples</div>`+
		`<div class="value">%s</div><div class="note">conversations that fit the context</div></div>`,
		humanCount(res.Mask.Examples))
	fmt.Fprintf(&b, `<div class="stat"><div class="label">elapsed</div>`+
		`<div class="value">%s</div><div class="note">both stages</div></div>`,
		shortDur(res.Elapsed.Round(time.Second)))
	b.WriteString(`</div>`)

	if res.Mask.Warning != "" {
		fmt.Fprintf(&b, `<div class="run-err">%s</div>`, html.EscapeString(res.Mask.Warning))
	}

	// The before-and-after is the whole point of the exercise, so it is shown
	// rather than described.
	if res.BaseSample != "" {
		fmt.Fprintf(&b, `<div class="note-box"><b>Before fine-tuning</b>, asked "what colour is the cat?",`+
			` the base model continued the text instead of answering:<div class="mono" style="margin-top:6px">%s</div></div>`,
			html.EscapeString(res.BaseSample))
	}

	if len(res.Answers) > 0 {
		b.WriteString(`<table class="dtable"><thead><tr><th></th><th>held-out question</th>` +
			`<th>the model said</th><th>wanted</th></tr></thead><tbody>`)
		shown := res.Answers
		if len(shown) > 16 {
			shown = shown[:16]
		}
		for _, a := range shown {
			b.WriteString(`<tr>`)
			if a.Correct {
				b.WriteString(`<td class="ready">&#10003;</td>`)
			} else {
				b.WriteString(`<td class="error">&#10007;</td>`)
			}
			fmt.Fprintf(&b, `<td>%s</td><td class="mono small">%s</td><td class="muted small">%s</td></tr>`,
				html.EscapeString(a.Question), html.EscapeString(a.Got), html.EscapeString(a.Want))
		}
		b.WriteString(`</tbody></table>`)
		if len(res.Answers) > len(shown) {
			fmt.Fprintf(&b, `<p class="muted small">Showing %d of %d held-out questions.</p>`,
				len(shown), len(res.Answers))
		}
	}

	b.WriteString(`</div>`)
	return b.String()
}
