package web

import (
	"context"
	"fmt"
	"html"
	"net/http"
	"strings"

	"github.com/exploded/llm/internal/corpus"
	"github.com/exploded/llm/internal/data"
)

// The corpus page.
//
// Before it existed the run form offered whatever .txt files happened to be in the
// corpus directory, and everything else the project could produce — the
// downloadable sources, the synthetic generators — was reachable only by reading
// the source and typing a command. The dashboard was the way in for training and
// nothing else, which made "no corpora found, run this command" the first thing a
// new user saw.

const taskCorpus = "corpus"

type corpusPageData struct {
	dashboardData
	Records []corpus.Record
	Dir     string

	// TableHTML is the same fragment the poll endpoint returns, so the page on
	// first load and the page after an action are produced by one function and
	// cannot drift apart.
	TableHTML string
}

func (s *Server) handleCorpusPage(w http.ResponseWriter, r *http.Request) {
	dir := s.CorpusDir()

	// Newest first: the manifest is append-only, and what someone wants to see is
	// what just happened, not what happened first.
	records := corpus.Manifest(dir)
	for i, j := 0, len(records)-1; i < j; i, j = i+1, j-1 {
		records[i], records[j] = records[j], records[i]
	}

	s.render(w, "corpus.html", corpusPageData{
		dashboardData: s.baseData("corpus", "Corpora"),
		Records:       records,
		Dir:           dir,
		TableHTML:     s.corpusPanel(nil),
	})
}

// handleCorpusFetch starts a download.
//
// The name is looked up in the compiled-in source list rather than used as a URL,
// which is the whole of the access control here: there is no way to express a
// request for anything that is not one of the catalogued corpora.
func (s *Server) handleCorpusFetch(w http.ResponseWriter, r *http.Request) {
	name := r.FormValue("name")
	dir := s.CorpusDir()
	limitMB := formInt(r, "limit", 0)

	err := s.startTask(taskCorpus, "downloading "+name,
		func(ctx context.Context, note func(string)) (string, error) {
			res, err := corpus.Download(ctx, dir, name, limitMB, func(p corpus.Progress) {
				if p.Total > 0 {
					note(fmt.Sprintf("%s of %s (%.0f%%)",
						humanBytes(int(p.Done)), humanBytes(int(p.Total)),
						100*float64(p.Done)/float64(p.Total)))
				} else {
					note(humanBytes(int(p.Done)) + " so far")
				}
			})
			if err != nil {
				return "", err
			}
			return fmt.Sprintf(
				`Downloaded <b>%s</b> — %s, fingerprint <code>%s</code>. It is now selectable on the New run page.`,
				html.EscapeString(res.Name), humanBytes(res.Bytes), html.EscapeString(res.Fingerprint)), nil
		})

	s.corpusFragment(w, err)
}

func (s *Server) handleCorpusGenerate(w http.ResponseWriter, r *http.Request) {
	kind := data.SyntheticKind(r.FormValue("kind"))
	dir := s.CorpusDir()
	cfg := data.SyntheticConfig{
		Kind:    kind,
		Lines:   formInt(r, "lines", 20000),
		Seed:    uint64(formInt(r, "seed", 1)),
		Items:   formInt(r, "items", 5),
		MaxTerm: formInt(r, "maxterm", 99),
		Modulus: formInt(r, "modulus", 97),
		SeqLen:  formInt(r, "seqlen", 24),
	}

	err := s.startTask(taskCorpus, "generating "+string(kind),
		func(ctx context.Context, note func(string)) (string, error) {
			note("generating")
			res, err := corpus.Generate(dir, cfg)
			if err != nil {
				return "", err
			}
			out := fmt.Sprintf(
				`Generated <b>%s</b> — %d examples, %s, fingerprint <code>%s</code>.`,
				html.EscapeString(res.Name), res.Examples, humanBytes(res.Bytes),
				html.EscapeString(res.Fingerprint))
			// One example, because the shape of the task is the thing worth checking
			// before spending minutes training on it.
			if res.Sample.Full != "" {
				out += fmt.Sprintf(`<div class="mono" style="margin-top:8px">%s<span class="tok-answer">%s</span></div>`,
					html.EscapeString(res.Sample.Prompt), html.EscapeString(res.Sample.Answer))
			}
			return out, nil
		})

	s.corpusFragment(w, err)
}

func (s *Server) handleCorpusDelete(w http.ResponseWriter, r *http.Request) {
	name := r.FormValue("name")
	var err error
	if name == s.Status().Spec.Corpus && s.Status().Active {
		err = fmt.Errorf("%s is the corpus the current run is training on", name)
	} else {
		err = corpus.Delete(s.CorpusDir(), name)
	}
	s.corpusFragment(w, err)
}

func (s *Server) handleCorpusStatus(w http.ResponseWriter, r *http.Request) {
	s.corpusFragment(w, nil)
}

func (s *Server) handleCorpusCancel(w http.ResponseWriter, r *http.Request) {
	s.cancelTask(taskCorpus)
	s.corpusFragment(w, nil)
}

func (s *Server) handleCorpusDismiss(w http.ResponseWriter, r *http.Request) {
	s.clearTask(taskCorpus)
	s.corpusFragment(w, nil)
}

// corpusFragment renders the task banner and the corpus table together.
//
// One fragment rather than two because they change together: a download that
// finishes both clears the banner and turns a row's button into a tick, and
// swapping them independently would show one without the other for a poll cycle.
func (s *Server) corpusFragment(w http.ResponseWriter, actionErr error) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	fmt.Fprint(w, s.corpusPanel(actionErr))
}

func (s *Server) corpusPanel(actionErr error) string {
	t := s.taskState(taskCorpus)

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
		fmt.Fprintf(&b, `<div class="run-status busy" hx-get="/corpus/status" hx-trigger="load delay:500ms" hx-target="#corpuspanel">`+
			`<span class="run-dot"></span><b>%s</b> — %s <span class="muted">(%s)</span>`+
			`<button class="linkish" hx-post="/corpus/cancel" hx-target="#corpuspanel">cancel</button></div>`,
			html.EscapeString(t.Label), html.EscapeString(note), shortDur(t.Elapsed()))
	case t.Done && t.Err != "":
		fmt.Fprintf(&b, `<div class="result bad"><b>%s failed:</b> %s`+
			`<button class="linkish" hx-post="/corpus/dismiss" hx-target="#corpuspanel">dismiss</button></div>`,
			html.EscapeString(t.Label), html.EscapeString(t.Err))
	case t.Done:
		fmt.Fprintf(&b, `<div class="result">%s`+
			`<button class="linkish" hx-post="/corpus/dismiss" hx-target="#corpuspanel">dismiss</button></div>`, t.Result)
	}

	b.WriteString(s.corpusTable())
	return b.String()
}

func (s *Server) corpusTable() string {
	dir := s.CorpusDir()
	entries := corpus.List(dir)
	active := s.Status()

	var b strings.Builder
	b.WriteString(`<table class="dtable"><thead><tr>` +
		`<th></th><th>corpus</th><th class="num">size</th><th>provenance</th><th></th>` +
		`</tr></thead><tbody>`)

	for _, e := range entries {
		b.WriteString(`<tr>`)

		// The tick is the answer to "can I train on this right now", which is the
		// only question the run form cares about.
		if e.Ready {
			b.WriteString(`<td class="ready" title="on disk and ready to train on">&#10003;</td>`)
		} else {
			b.WriteString(`<td class="notready" title="not downloaded yet">&#183;</td>`)
		}

		fmt.Fprintf(&b, `<td><b>%s</b>`, html.EscapeString(e.Name))
		if e.Synthetic {
			b.WriteString(` <span class="tag">synthetic</span>`)
		}
		fmt.Fprintf(&b, `<div class="muted small">%s</div></td>`, html.EscapeString(e.Desc))

		if e.Ready {
			fmt.Fprintf(&b, `<td class="num">%s</td>`, humanBytes(int(e.Bytes)))
		} else {
			b.WriteString(`<td class="num muted">-</td>`)
		}

		b.WriteString(`<td class="small muted">`)
		if e.Fingerprint != "" {
			fmt.Fprintf(&b, `<code>%s</code><br>%s<br>%s`,
				html.EscapeString(e.Fingerprint),
				e.Fetched.Local().Format("2006-01-02 15:04"),
				html.EscapeString(truncate(e.Origin, 64)))
		} else if e.Ready {
			b.WriteString(`not recorded in the manifest`)
		}
		b.WriteString(`</td>`)

		// Sanitised for the same reason as the checkpoint ids: this lands inside a
		// CSS selector, and a corpus called "my.data" would quietly stop including
		// its own options.
		id := domID(e.Name)

		b.WriteString(`<td class="actions">`)
		switch {
		case e.Synthetic:
			fmt.Fprintf(&b, `<button hx-post="/corpus/generate" hx-vals='{"kind":%q}' hx-include="#gen-%s" hx-target="#corpuspanel">%s</button>`,
				e.Name, id, map[bool]string{true: "Regenerate", false: "Generate"}[e.Ready])
		case !e.Ready && isDownloadable(e.Name):
			fmt.Fprintf(&b, `<button hx-post="/corpus/fetch" hx-vals='{"name":%q}' hx-target="#corpuspanel">Download</button>`, e.Name)
		}
		if e.Ready {
			busy := active.Active && active.Spec.Corpus == e.Name
			disabled := ""
			title := "delete the file; the manifest entry is kept"
			if busy {
				disabled, title = " disabled", "the current run is training on this corpus"
			}
			fmt.Fprintf(&b,
				`<button class="danger"%s title="%s" hx-post="/corpus/delete" hx-vals='{"name":%q}' `+
					`hx-confirm="Delete %s.txt?" hx-target="#corpuspanel">Delete</button>`,
				disabled, title, e.Name, html.EscapeString(e.Name))
		}
		// The options go below the buttons rather than between them, so Generate
		// and Delete stay on one line instead of Delete wrapping under the fields.
		if e.Synthetic {
			b.WriteString(syntheticControls(e.Name, id))
		}
		b.WriteString(`</td></tr>`)
	}
	b.WriteString(`</tbody></table>`)
	return b.String()
}

// syntheticControls renders the per-task generation parameters.
//
// Only the ones that affect the task in question: showing "largest operand" next
// to the copy task would invite the reasonable assumption that it does something.
func syntheticControls(kind, id string) string {
	var fields []string
	num := func(label, field, value, hint string) string {
		return fmt.Sprintf(
			`<label class="inline">%s<input type="number" name="%s" value="%s" title="%s"></label>`,
			label, field, value, hint)
	}

	switch data.SyntheticKind(kind) {
	case data.KindAddition:
		fields = append(fields, num("max operand", "maxterm", "99", "largest number in a sum"))
	case data.KindSort, data.KindCopy, data.KindReverse:
		fields = append(fields, num("items", "items", "5", "sequence length"))
	case data.KindInduction:
		fields = append(fields, num("sequence", "seqlen", "24", "tokens per line"))
	case data.KindModAdd:
		fields = append(fields, num("modulus", "modulus", "97", "prime base; the task has modulus^2 distinct questions"))
	}
	// Every task takes these two.
	fields = append(fields,
		num("lines", "lines", "20000", "examples to generate"),
		num("seed", "seed", "1", "same seed, same corpus"))

	return fmt.Sprintf(`<div class="genopts" id="gen-%s">%s</div>`, id, strings.Join(fields, ""))
}

func isDownloadable(name string) bool {
	for _, s := range corpus.Sources() {
		if s.Name == name {
			return true
		}
	}
	return false
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
