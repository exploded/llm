package web

import (
	"context"
	"fmt"
	"html"
	"net/http"
	"strconv"
	"strings"

	"github.com/exploded/llm/internal/corpus"
	"github.com/exploded/llm/internal/data"
	"github.com/exploded/llm/internal/runner"
	"github.com/exploded/llm/internal/tokenizer"
)

// The tokenizer benchmark, run from the explorer page.
//
// The explorer answers "how does this text get split?", which is the question
// worth asking while looking at one example. This answers the other one: across a
// whole corpus, which tokenizer compresses best, how fast is it, and what does its
// vocabulary cost in parameters. Both are properties of the tokenizer alone —
// neither can tell you which produces the better model, which is what the
// tokenizer study exists for.

const taskBench = "bench"

func (s *Server) handleTokenizerBench(w http.ResponseWriter, r *http.Request) {
	corpusName := r.FormValue("corpus")
	dir := s.CorpusDir()
	cfg := tokenizer.BenchConfig{
		MergeCounts: parseMergeList(r.FormValue("merges")),
		WordVocab:   formInt(r, "wordvocab", 4096),
		EmbedDim:    formInt(r, "embed", 128),
	}

	err := s.startTask(taskBench, "benchmarking against "+corpusName,
		func(ctx context.Context, note func(string)) (string, error) {
			path, err := corpus.Path(dir, corpusName)
			if err != nil {
				return "", err
			}
			note("loading the corpus")
			c, err := data.LoadFile(path, runner.ValFraction)
			if err != nil {
				return "", err
			}

			// Cancellation is checked between variants rather than inside one:
			// training a 2048-merge BPE is a single uninterruptible call, and the
			// alternative would be threading a context through the tokenizer.
			var rows []tokenizer.BenchRow
			done := make(chan struct{})
			go func() {
				defer close(done)
				rows = tokenizer.Bench(c.Train, c.Val, cfg, func(label string, i, total int) {
					note(fmt.Sprintf("training %s (%d of %d)", label, i+1, total))
				})
			}()
			select {
			case <-done:
			case <-ctx.Done():
				<-done // let it finish rather than leaking the goroutine
				return "", ctx.Err()
			}
			return renderBench(c.Name, rows), nil
		})

	s.benchFragment(w, err)
}

func (s *Server) handleTokenizerBenchStatus(w http.ResponseWriter, r *http.Request) {
	s.benchFragment(w, nil)
}

func (s *Server) handleTokenizerBenchCancel(w http.ResponseWriter, r *http.Request) {
	s.cancelTask(taskBench)
	s.benchFragment(w, nil)
}

func (s *Server) benchFragment(w http.ResponseWriter, actionErr error) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	fmt.Fprint(w, s.benchPanel(actionErr))
}

func (s *Server) benchPanel(actionErr error) string {
	t := s.taskState(taskBench)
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
		fmt.Fprintf(&b, `<div class="run-status busy" hx-get="/tokenizer/bench/status" hx-trigger="load delay:600ms" hx-target="#benchpanel">`+
			`<span class="run-dot"></span><b>%s</b> — %s <span class="muted">(%s)</span>`+
			`<button class="linkish" hx-post="/tokenizer/bench/cancel" hx-target="#benchpanel">cancel</button></div>`,
			html.EscapeString(t.Label), html.EscapeString(note), shortDur(t.Elapsed()))
	case t.Done && t.Err != "":
		fmt.Fprintf(&b, `<div class="run-status bad"><b>Benchmark failed:</b> %s</div>`,
			html.EscapeString(t.Err))
	case t.Done:
		b.WriteString(t.Result)
	default:
		b.WriteString(`<p class="muted">Pick a corpus and press Run benchmark. ` +
			`Training the larger BPE variants takes a few seconds each.</p>`)
	}
	return b.String()
}

func renderBench(corpusName string, rows []tokenizer.BenchRow) string {
	var b strings.Builder
	fmt.Fprintf(&b, `<p class="muted">%d tokenizers on <b>%s</b>, measured on its held-out split.</p>`,
		len(rows), html.EscapeString(corpusName))

	// The best compression that still round-trips exactly. A lossy tokenizer can
	// always win on bytes/token by throwing text away, so marking it as the winner
	// would be rewarding the failure.
	bestIdx := -1
	for i, r := range rows {
		if r.Roundtrips && (bestIdx < 0 || r.BytesPerToken > rows[bestIdx].BytesPerToken) {
			bestIdx = i
		}
	}

	b.WriteString(`<table class="dtable"><thead><tr>` +
		`<th>tokenizer</th><th class="num">vocab</th><th class="num">tokens</th>` +
		`<th class="num">bytes/tok</th><th class="num">train</th><th class="num">unk%</th>` +
		`<th class="num">enc MB/s</th><th class="num">dec MB/s</th><th>exact</th>` +
		`<th class="num">embed params</th></tr></thead><tbody>`)

	for i, r := range rows {
		if i == bestIdx {
			b.WriteString(`<tr class="best">`)
		} else {
			b.WriteString(`<tr>`)
		}
		fmt.Fprintf(&b, `<td>%s</td>`, html.EscapeString(r.Name))
		fmt.Fprintf(&b, `<td class="num">%d</td>`, r.Vocab)
		fmt.Fprintf(&b, `<td class="num">%s</td>`, humanCount(r.Tokens))
		fmt.Fprintf(&b, `<td class="num"><b>%.2f</b></td>`, r.BytesPerToken)
		fmt.Fprintf(&b, `<td class="num">%s</td>`, shortDur(r.TrainTime))
		if r.UnknownPct > 0 {
			fmt.Fprintf(&b, `<td class="num error">%.2f</td>`, r.UnknownPct)
		} else {
			fmt.Fprintf(&b, `<td class="num muted">0</td>`)
		}
		fmt.Fprintf(&b, `<td class="num">%.1f</td><td class="num">%.1f</td>`, r.EncodeMBs, r.DecodeMBs)
		if r.Roundtrips {
			b.WriteString(`<td class="ready">&#10003;</td>`)
		} else {
			b.WriteString(`<td class="error"><b>NO</b></td>`)
		}
		fmt.Fprintf(&b, `<td class="num">%s</td>`, humanCount(r.EmbedParams))
		b.WriteString(`</tr>`)
	}
	b.WriteString(`</tbody></table>`)

	b.WriteString(`<div class="note-box"><b>Reading this table.</b>
<ul style="margin:8px 0 0 18px;padding:0">
<li><b>bytes/tok</b> is compression: higher is better, meaning fewer tokens for the
  same text, a longer effective context and less compute per unit of content. The
  marked row is the best that still round-trips exactly.</li>
<li><b>unk%</b> is the fraction that became the unknown marker. Any nonzero value
  means information was destroyed at encode time, putting a floor under the
  achievable loss that no amount of training can lower.</li>
<li><b>exact</b> is whether decoding restores the input. A "NO" means this
  tokenizer is not modelling the corpus you think it is.</li>
<li><b>embed params</b> is the embedding table at the chosen width, and the same
  again for the tied output projection. This is the hidden cost of a large
  vocabulary, and it is why the best compression is not automatically the right
  choice.</li>
</ul>
<p style="margin:10px 0 0">What this cannot tell you is which tokenizer produces
the better <i>model</i>. Compression is necessary but not sufficient — a tokenizer
can compress well and still be hard to predict. That needs a training run each,
which is what the <a href="/study">Study</a> page does.</p></div>`)

	return b.String()
}

// parseMergeList reads the comma-separated merge counts, ignoring anything that
// is not a positive number rather than failing the whole request over a stray
// comma.
func parseMergeList(s string) []int {
	var out []int
	for _, p := range strings.Split(s, ",") {
		if n, err := strconv.Atoi(strings.TrimSpace(p)); err == nil && n > 0 && n <= tokenizerMaxMerges {
			out = append(out, n)
		}
	}
	return out
}

const tokenizerMaxMerges = 50_000
