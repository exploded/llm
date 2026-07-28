package web

import (
	"context"
	"fmt"
	"html"
	"net/http"
	"path/filepath"
	"strings"

	"github.com/exploded/llm/internal/ckpt"
	"github.com/exploded/llm/internal/corpus"
	"github.com/exploded/llm/internal/data"
	"github.com/exploded/llm/internal/eval"
	"github.com/exploded/llm/internal/optim"
	"github.com/exploded/llm/internal/runner"
)

// The checkpoints page: saving, loading, scoring and deleting trained models.
//
// This is the piece whose absence made the dashboard a demo rather than a tool. A
// run started from the UI trained a model and then dropped it on the floor —
// there was no way to keep the weights, and no way to get an old set back. Every
// checkpoint in runs/ had been produced by a command line.

const taskCkpt = "ckpt"

type ckptPageData struct {
	dashboardData
	Dir       string
	Corpora   []string
	TableHTML string
	Suggested string
}

func (s *Server) handleCheckpointsPage(w http.ResponseWriter, r *http.Request) {
	s.render(w, "checkpoints.html", ckptPageData{
		dashboardData: s.baseData("checkpoints", "Checkpoints"),
		Dir:           s.CheckpointDir(),
		Corpora:       runner.Corpora(s.CorpusDir()),
		TableHTML:     s.ckptPanel(nil),
		Suggested:     s.suggestedName(),
	})
}

// suggestedName proposes a file name describing the current model, so that a
// directory of checkpoints is readable without opening any of them.
func (s *Server) suggestedName() string {
	st := s.Status()
	opts := s.snapshotOpts()
	if opts.Model == nil {
		return "run"
	}
	name := st.Spec.Corpus
	if name == "" && opts.Corpus != nil {
		name = opts.Corpus.Name
	}
	if name == "" {
		name = "run"
	}
	if opts.Tokenizer != nil {
		name += "-" + opts.Tokenizer.Name()
	}
	return name
}

func (s *Server) handleCheckpointSave(w http.ResponseWriter, r *http.Request) {
	s.ckptFragment(w, s.saveCheckpoint(r.FormValue("name")))
}

// saveCheckpoint writes the live model and its tokenizer.
//
// Saving mid-run is allowed. The weights are being mutated by the trainer as they
// are written, so the file is a smear across a few steps rather than a clean
// snapshot — which at this scale is indistinguishable from a checkpoint taken one
// step earlier, and is far better than refusing to save until training ends.
func (s *Server) saveCheckpoint(rawName string) error {
	name, err := ckpt.SafeName(rawName)
	if err != nil {
		return err
	}
	opts := s.snapshotOpts()
	if opts.Model == nil || opts.Tokenizer == nil {
		return fmt.Errorf("there is no model to save yet; start a run first")
	}

	st := s.Status()
	meta := ckpt.Meta{
		Config:        opts.Config,
		TokenizerName: opts.Tokenizer.Name(),
		Step:          s.latestProgress().Step,
	}
	if opts.Corpus != nil {
		meta.CorpusFingerprint = data.Fingerprint(opts.Corpus.Train + opts.Corpus.Val)
	}
	if p := s.lastEvalProgress(); p.HasEval {
		meta.ValLoss, meta.ValBitsByte = p.ValLoss, p.ValBitsByte
	}
	meta.TrainLoss = s.latestProgress().TrainLoss
	meta.Elapsed = st.Elapsed.Seconds()

	// Optimiser moments are saved when there is a trainer to take them from.
	// Resuming without them restarts Adam's estimates at zero, and the first steps
	// after a resume are then badly scaled — a loss spike that looks like the
	// checkpoint is corrupt.
	var opt *optim.AdamW
	if b := s.builtRun(); b != nil && b.Trainer != nil {
		opt = b.Trainer.Optimizer()
		meta.Step = opt.Steps()
	}

	return ckpt.SaveBundle(filepath.Join(s.CheckpointDir(), name), opts.Model, opt, opts.Tokenizer, meta)
}

// handleCheckpointLoad installs a saved model as the live one.
//
// This is what makes the playground, chat and evaluation pages useful across
// restarts: without it, the only model those pages could ever see was one trained
// in the current process.
func (s *Server) handleCheckpointLoad(w http.ResponseWriter, r *http.Request) {
	name := r.FormValue("name")

	var err error
	if st := s.Status(); st.Active {
		err = fmt.Errorf("a %s job is running; stop it before loading a different model", st.Kind)
	} else {
		var path string
		if path, err = ckpt.Resolve(s.CheckpointDir(), name); err == nil {
			var b *ckpt.Bundle
			if b, err = ckpt.LoadBundle(path); err == nil {
				s.installBundle(name, b)
			}
		}
	}
	s.ckptFragment(w, err)
}

func (s *Server) handleCheckpointDelete(w http.ResponseWriter, r *http.Request) {
	s.ckptFragment(w, ckpt.Remove(s.CheckpointDir(), r.FormValue("name")))
}

// handleCheckpointEval scores a checkpoint against a corpus.
//
// Deliberately a background task rather than an inline response: a full pass over
// a validation split runs to hundreds of batches, which is seconds to a minute,
// and an HTTP handler doing it inline is a page that appears to have hung.
func (s *Server) handleCheckpointEval(w http.ResponseWriter, r *http.Request) {
	name := r.FormValue("name")
	corpusName := r.FormValue("corpus")
	batch := formInt(r, "batch", 16)
	ckptDir, corpusDir := s.CheckpointDir(), s.CorpusDir()

	err := s.startTask(taskCkpt, "evaluating "+name,
		func(ctx context.Context, note func(string)) (string, error) {
			path, err := ckpt.Resolve(ckptDir, name)
			if err != nil {
				return "", err
			}
			note("loading the checkpoint")
			b, err := ckpt.LoadBundle(path)
			if err != nil {
				return "", err
			}

			corpusPath, err := corpus.Path(corpusDir, corpusName)
			if err != nil {
				return "", err
			}
			note("tokenizing " + corpusName)
			c, err := data.LoadFile(corpusPath, runner.ValFraction)
			if err != nil {
				return "", err
			}

			res, err := eval.Run(ctx, b.Model, b.Tok, c, batch, b.Meta.CorpusFingerprint,
				func(done, total int) {
					if done%10 == 0 || done == total {
						note(fmt.Sprintf("batch %d of %d", done, total))
					}
				})
			if err != nil {
				return "", err
			}
			return renderEval(name, res), nil
		})

	s.ckptFragment(w, err)
}

func (s *Server) handleCheckpointStatus(w http.ResponseWriter, r *http.Request) {
	s.ckptFragment(w, nil)
}

func (s *Server) handleCheckpointCancel(w http.ResponseWriter, r *http.Request) {
	s.cancelTask(taskCkpt)
	s.ckptFragment(w, nil)
}

func (s *Server) handleCheckpointDismiss(w http.ResponseWriter, r *http.Request) {
	s.clearTask(taskCkpt)
	s.ckptFragment(w, nil)
}

func (s *Server) ckptFragment(w http.ResponseWriter, actionErr error) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	fmt.Fprint(w, s.ckptPanel(actionErr))
}

func (s *Server) ckptPanel(actionErr error) string {
	t := s.taskState(taskCkpt)

	var b strings.Builder
	if actionErr != nil {
		fmt.Fprintf(&b, `<div class="run-status bad"><b>Cannot do that:</b> %s</div>`,
			html.EscapeString(actionErr.Error()))
	}
	switch {
	case t.Running:
		note := t.Note
		if note == "" {
			note = "working"
		}
		fmt.Fprintf(&b, `<div class="run-status busy" hx-get="/checkpoints/status" hx-trigger="load delay:500ms" hx-target="#ckptpanel">`+
			`<span class="run-dot"></span><b>%s</b> — %s <span class="muted">(%s)</span>`+
			`<button class="linkish" hx-post="/checkpoints/cancel" hx-target="#ckptpanel">cancel</button></div>`,
			html.EscapeString(t.Label), html.EscapeString(note), shortDur(t.Elapsed()))
	case t.Done && t.Err != "":
		fmt.Fprintf(&b, `<div class="result bad"><b>%s failed:</b> %s`+
			`<button class="linkish" hx-post="/checkpoints/dismiss" hx-target="#ckptpanel">dismiss</button></div>`,
			html.EscapeString(t.Label), html.EscapeString(t.Err))
	case t.Done:
		fmt.Fprintf(&b, `<div class="result">%s`+
			`<button class="linkish" hx-post="/checkpoints/dismiss" hx-target="#ckptpanel">dismiss</button></div>`, t.Result)
	}

	b.WriteString(s.ckptTable())
	return b.String()
}

func (s *Server) ckptTable() string {
	entries := ckpt.List(s.CheckpointDir())
	if len(entries) == 0 {
		return `<p class="muted">No checkpoints yet. Train a model on the <a href="/run">New run</a> page, ` +
			`then save it above.</p>`
	}
	loaded := s.loadedName()
	corpora := runner.Corpora(s.CorpusDir())
	busy := s.Status().Active

	var b strings.Builder
	b.WriteString(`<table class="dtable"><thead><tr>` +
		`<th>checkpoint</th><th>model</th><th class="num">step</th><th class="num">bits/byte</th>` +
		`<th class="num">size</th><th>evaluate against</th><th></th></tr></thead><tbody>`)

	for _, e := range entries {
		b.WriteString(`<tr>`)

		fmt.Fprintf(&b, `<td><b>%s</b>`, html.EscapeString(e.Name))
		if e.Name == loaded {
			b.WriteString(` <span class="tag on">loaded</span>`)
		}
		fmt.Fprintf(&b, `<div class="muted small">%s</div>`, e.Modified.Local().Format("2006-01-02 15:04"))
		if e.Err != "" {
			fmt.Fprintf(&b, `<div class="error small">%s</div>`, html.EscapeString(e.Err))
		} else if !e.HasTokenizer {
			b.WriteString(`<div class="error small">no tokenizer saved beside it, so it cannot be loaded</div>`)
		}
		b.WriteString(`</td>`)

		if e.Err == "" {
			c := e.Meta.Config
			fmt.Fprintf(&b, `<td class="small">%s, vocab %d<div class="muted">%dL %dH %dd, ctx %d</div></td>`,
				html.EscapeString(e.Meta.TokenizerName), c.VocabSize,
				c.NLayer, c.NHead, c.NEmbd, c.BlockSize)
			fmt.Fprintf(&b, `<td class="num">%d</td>`, e.Meta.Step)
			if e.Meta.ValBitsByte > 0 {
				fmt.Fprintf(&b, `<td class="num">%.4f</td>`, e.Meta.ValBitsByte)
			} else {
				b.WriteString(`<td class="num muted">-</td>`)
			}
		} else {
			b.WriteString(`<td class="muted small">unreadable</td><td class="num muted">-</td><td class="num muted">-</td>`)
		}
		fmt.Fprintf(&b, `<td class="num">%s</td>`, humanBytes(int(e.Bytes)))

		// Evaluation needs a corpus, and which one is a real choice: scoring
		// against the corpus it trained on measures fit, scoring against another
		// measures transfer, and they are not the same claim.
		// The id has to survive being written into a CSS selector by hx-include,
		// and a checkpoint is always called something.ckpt — which as a selector
		// reads as "id something, class ckpt" and matches nothing at all.
		id := domID(e.Name)

		b.WriteString(`<td>`)
		if e.Usable() && len(corpora) > 0 {
			fmt.Fprintf(&b, `<select name="corpus" id="evalcorpus-%s">`, id)
			for _, c := range corpora {
				fmt.Fprintf(&b, `<option value="%s">%s</option>`, html.EscapeString(c), html.EscapeString(c))
			}
			b.WriteString(`</select>`)
		} else if e.Usable() {
			b.WriteString(`<span class="muted small">no corpora</span>`)
		}
		b.WriteString(`</td>`)

		b.WriteString(`<td class="actions">`)
		if e.Usable() {
			if len(corpora) > 0 {
				fmt.Fprintf(&b, `<button hx-post="/checkpoints/eval" hx-vals='{"name":%q}' hx-include="#evalcorpus-%s" hx-target="#ckptpanel">Evaluate</button>`,
					e.Name, id)
			}
			disabled := ""
			title := "make this the live model for the playground and chat"
			if busy {
				disabled, title = " disabled", "a job is running; stop it first"
			}
			fmt.Fprintf(&b, `<button%s title="%s" hx-post="/checkpoints/load" hx-vals='{"name":%q}' hx-target="#ckptpanel">Load</button>`,
				disabled, title, e.Name)
		}
		fmt.Fprintf(&b,
			`<button class="danger" hx-post="/checkpoints/delete" hx-vals='{"name":%q}' `+
				`hx-confirm="Delete %s and its tokenizer?" hx-target="#ckptpanel">Delete</button>`,
			e.Name, html.EscapeString(e.Name))
		b.WriteString(`</td></tr>`)
	}
	b.WriteString(`</tbody></table>`)
	return b.String()
}

// renderEval formats an evaluation result.
//
// Bits per byte is given the emphasis because it is the only figure here that is
// comparable between two models that tokenize differently. Loss and perplexity are
// shown beside it precisely so the difference is visible rather than assumed.
func renderEval(name string, r eval.Result) string {
	var b strings.Builder
	fmt.Fprintf(&b, `<div><b>%s</b> on %s — %s of held-out text, %s tokens over %d batches</div>`,
		html.EscapeString(name), html.EscapeString(r.Corpus),
		humanBytes(r.Bytes), humanCount(r.Tokens), r.Batches)

	b.WriteString(`<div class="stats" style="margin-top:10px">`)
	stat := func(label, value, note string) {
		fmt.Fprintf(&b, `<div class="stat"><div class="label">%s</div><div class="value">%s</div><div class="note">%s</div></div>`,
			label, value, note)
	}
	stat("bits/byte", fmt.Sprintf("%.4f", r.BitsPerByte), "comparable across any tokenizer")
	stat("compression", fmt.Sprintf("%.2fx", r.Compression), "versus the 8 bits/byte it started as")
	stat("mean loss", fmt.Sprintf("%.4f", r.MeanLoss),
		fmt.Sprintf("nats/token, range %.3f-%.3f", r.MinLoss, r.MaxLoss))
	stat("perplexity", fmt.Sprintf("%.2f", r.Perplexity), "only comparable within this tokenizer")
	stat("bytes/token", fmt.Sprintf("%.2f", r.BytesPerToken), r.Tokenizer+", vocab "+humanCount(r.VocabSize))
	b.WriteString(`</div>`)

	if r.Warning != "" {
		fmt.Fprintf(&b, `<div class="run-err">%s</div>`, html.EscapeString(r.Warning))
	}
	return b.String()
}
