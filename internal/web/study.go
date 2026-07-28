package web

import (
	"context"
	"fmt"
	"html"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/exploded/llm/internal/corpus"
	"github.com/exploded/llm/internal/data"
	"github.com/exploded/llm/internal/runner"
	"github.com/exploded/llm/internal/study"
)

// The tokenizer study: one training run per tokenizer, under matched compute.
//
// The longest-running thing the dashboard can start — seven models by default —
// which is exactly why it belongs here rather than on a command line. A run that
// takes twenty minutes and prints a table at the end is a run you cannot watch;
// this one fills the table in as each variant finishes, so a result that is
// already obvious after three variants does not cost you the other four.

type studyState struct {
	mu       sync.RWMutex
	spec     study.Spec
	progress study.Progress
	results  []study.Result
	done     bool
}

type studyPageData struct {
	dashboardData
	Spec      study.Spec
	Corpora   []string
	Variants  []string
	PanelHTML string
}

func (s *Server) handleStudyPage(w http.ResponseWriter, r *http.Request) {
	s.study.mu.RLock()
	spec := s.study.spec
	s.study.mu.RUnlock()
	if spec.Corpus == "" {
		spec = study.Default()
		if c := runner.Corpora(s.CorpusDir()); len(c) > 0 {
			spec.Corpus = c[0]
		}
	}

	s.render(w, "study.html", studyPageData{
		dashboardData: s.baseData("study", "Tokenizer study"),
		Spec:          spec,
		Corpora:       runner.Corpora(s.CorpusDir()),
		Variants:      study.VariantLabels(),
		PanelHTML:     s.studyPanel(nil),
	})
}

func (s *Server) handleStudyStart(w http.ResponseWriter, r *http.Request) {
	// The variant checkboxes are the one field read as a list rather than through
	// FormValue, so this is the one handler that has to parse the body itself.
	parseAnyForm(r)
	spec := study.Spec{
		Corpus:  r.FormValue("corpus"),
		Budget:  formInt(r, "budget", 2_000_000),
		Batch:   formInt(r, "batch", 16),
		Context: formInt(r, "context", 128),
		NLayer:  formInt(r, "layers", 4),
		NEmbd:   formInt(r, "embd", 128),
		LR:      formFloat(r, "lr", 1e-3),
		Seed:    uint64(formInt(r, "seed", 1)),
		Only:    r.Form["variant"],
	}
	s.studyFragment(w, s.startStudy(spec))
}

func (s *Server) startStudy(spec study.Spec) error {
	if !s.CanRun() {
		return fmt.Errorf("this dashboard cannot start its own runs")
	}
	if err := spec.Validate(); err != nil {
		return err
	}

	// The corpus is loaded before the slot is claimed: it is the one failure that
	// is both likely and instant, and finding it after stopping a training run
	// would be a poor trade.
	path, err := corpus.Path(s.CorpusDir(), spec.Corpus)
	if err != nil {
		return err
	}
	c, err := data.LoadFile(path, runner.ValFraction)
	if err != nil {
		return err
	}

	s.study.mu.Lock()
	s.study.spec, s.study.results, s.study.done = spec, nil, false
	s.study.progress = study.Progress{}
	s.study.mu.Unlock()

	return s.startJob(JobStudy, "tokenizer study on "+spec.Corpus, runner.Spec{Corpus: spec.Corpus},
		func(ctx context.Context, gen uint64) {
			s.setRunState(gen, StateRunning)

			results, err := study.Run(ctx, spec, c, func(p study.Progress) {
				s.study.mu.Lock()
				s.study.progress = p
				s.study.mu.Unlock()
			})

			s.study.mu.Lock()
			s.study.results, s.study.done = results, true
			s.study.mu.Unlock()

			switch {
			case err == context.Canceled || ctx.Err() != nil:
				// Partial results are kept. The variants that finished are as valid
				// as they would have been had the rest run, and discarding them
				// because of a Stop press would waste real compute.
				s.finish(gen, StateStopped, "")
			case err != nil:
				s.finish(gen, StateFailed, err.Error())
			default:
				s.finish(gen, StateFinished, "")
			}
		})
}

func (s *Server) handleStudyStop(w http.ResponseWriter, r *http.Request) {
	s.StopRun()
	s.studyFragment(w, nil)
}

func (s *Server) handleStudyStatus(w http.ResponseWriter, r *http.Request) {
	s.studyFragment(w, nil)
}

func (s *Server) studyFragment(w http.ResponseWriter, actionErr error) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	fmt.Fprint(w, s.studyPanel(actionErr))
}

func (s *Server) studyPanel(actionErr error) string {
	st := s.Status()
	s.study.mu.RLock()
	prog, results, done, spec := s.study.progress, s.study.results, s.study.done, s.study.spec
	s.study.mu.RUnlock()

	var b strings.Builder
	if actionErr != nil {
		fmt.Fprintf(&b, `<div class="run-status bad"><b>Cannot start:</b> %s</div>`,
			html.EscapeString(actionErr.Error()))
	}

	switch {
	case st.Active && st.Kind == JobStudy:
		b.WriteString(`<div class="run-status busy" hx-get="/study/status" hx-trigger="load delay:1s" hx-target="#studypanel">`)
		b.WriteString(`<span class="run-dot"></span>`)
		if prog.Building {
			fmt.Fprintf(&b, `<b>%s</b> — training the tokenizer`, html.EscapeString(prog.Variant))
		} else {
			fmt.Fprintf(&b, `<b>%s</b> — variant %d of %d, step %d of %d`,
				html.EscapeString(prog.Variant), prog.Index+1, prog.Total, prog.Step, prog.Steps)
		}
		fmt.Fprintf(&b, ` <span class="muted">(%s)</span>`, shortDur(st.Elapsed))
		b.WriteString(`<button class="linkish" hx-post="/study/stop" hx-target="#studypanel">stop</button></div>`)

	case st.Kind == JobStudy && st.State == StateFailed:
		fmt.Fprintf(&b, `<div class="run-status bad"><b>Study failed:</b> %s</div>`, html.EscapeString(st.Err))

	case st.Busy(JobStudy):
		fmt.Fprintf(&b, `<div class="run-status"><span class="run-dot"></span>`+
			`A %s job is running. The study trains seven models and needs the same CPU, so stop it first.</div>`,
			html.EscapeString(st.Kind))
	}

	if len(results) > 0 {
		b.WriteString(renderStudy(results, spec, done && st.State == StateStopped))
	}
	return b.String()
}

func renderStudy(results []study.Result, spec study.Spec, partial bool) string {
	var b strings.Builder

	if partial {
		b.WriteString(`<div class="run-status"><span class="run-dot"></span>` +
			`Stopped early. The variants below finished and their numbers are valid; the rest were not run.</div>`)
	}

	b.WriteString(`<table class="dtable"><thead><tr>` +
		`<th></th><th>tokenizer</th><th class="num">vocab</th><th class="num">bytes/tok</th>` +
		`<th class="num">steps</th><th class="num">val loss</th><th class="num">BITS/BYTE</th>` +
		`<th class="num">params</th><th class="num">time</th></tr></thead><tbody>`)

	for _, r := range results {
		if r.Best {
			b.WriteString(`<tr class="best">`)
			b.WriteString(`<td title="lowest bits per byte">&#9656;</td>`)
		} else {
			b.WriteString(`<tr><td></td>`)
		}
		fmt.Fprintf(&b, `<td>%s</td><td class="num">%d</td><td class="num">%.2f</td>`+
			`<td class="num">%d</td><td class="num">%.4f</td><td class="num"><b>%.4f</b></td>`+
			`<td class="num">%s</td><td class="num">%s</td></tr>`,
			html.EscapeString(r.Label), r.Vocab, r.BytesPerToken, r.Steps,
			r.ValLoss, r.BitsPerByte, humanCount(r.Params),
			shortDur(r.Elapsed.Round(time.Second)))
	}
	b.WriteString(`</tbody></table>`)

	b.WriteString(`<h3 style="font-size:13px;margin:18px 0 8px">Samples</h3><table class="dtable"><tbody>`)
	for _, r := range results {
		fmt.Fprintf(&b, `<tr><td style="width:150px">%s</td><td class="mono small">%s</td></tr>`,
			html.EscapeString(r.Label), html.EscapeString(r.Sample))
	}
	b.WriteString(`</tbody></table>`)

	fmt.Fprintf(&b, `<div class="note-box"><b>How to read this.</b>
<p style="margin:8px 0 0"><b>BITS/BYTE</b> decides the winner. It is the only figure
here comparable across tokenizers, because it divides by bytes of source text rather
than by tokens — removing the tokenizer from the denominator entirely. It also reads
directly: the size, in bits per byte, to which the model could compress the text.</p>
<p style="margin:8px 0 0"><b>VAL LOSS</b> is shown precisely because it would mislead
you. Rank the table by it and you pick a different winner, because a tokenizer with
larger tokens faces a harder per-token prediction problem and scores worse while
being better.</p>
<p style="margin:8px 0 0">Every variant saw the same %s tokens, not the same number of
epochs. Better compression means fewer tokens per epoch, so an equal-epoch comparison
would quietly give the compressed tokenizers less training and then blame the
tokenizer.</p>
<p style="margin:8px 0 0"><b>What this still does not control for</b> is parameter
count: a larger vocabulary means a larger embedding table, so those variants have
more parameters. To separate "better tokenization" from "more parameters", rerun with
the embedding width adjusted so the totals match.</p></div>`,
		humanCount(study.TokensSeen(spec)))

	return b.String()
}
