package web

import (
	"context"
	"fmt"
	"html"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/exploded/llm/internal/ckpt"
	"github.com/exploded/llm/internal/runner"
	"github.com/exploded/llm/internal/train"
)

// Run state machine.
//
//	idle ──start──▶ building ──▶ running ──┬──▶ finished
//	  ▲                  │           │     └──▶ stopped   (stop, or a new start)
//	  └──────────────────┴───────────┴────────▶ failed
//
// Building is a state rather than part of starting because it is slow: training
// a BPE tokenizer over a megabyte takes seconds, and an HTTP handler that did it
// inline would look like a hung page.
const (
	StateIdle     = "idle"
	StateBuilding = "building"
	StateRunning  = "running"
	StateStopping = "stopping"
	StateFinished = "finished"
	StateStopped  = "stopped"
	StateFailed   = "failed"
)

// Job kinds. All three train models on the same CPU, so only one runs at a time
// and they share the state machine above. Letting a study start on top of a
// training run would not produce two results — it would produce two runs at half
// speed, and a dashboard whose loss curve interleaves them.
const (
	JobTrain = "train"
	JobSFT   = "sft"
	JobStudy = "study"
)

// runState is everything about the current run, guarded by runMu.
type runState struct {
	state string
	spec  runner.Spec
	err   string

	// kind is which of the three job types holds the slot, and label is how to
	// describe it to someone looking at another page. A training run is described
	// by its spec; the other two need words.
	kind    string
	label   string
	started time.Time

	cancel context.CancelFunc
	// done closes when the run goroutine exits, so a new start can wait for the
	// previous one to release the CPU rather than training two models at once.
	done chan struct{}

	// gen identifies this run. A cancelled trainer only notices between steps, so
	// a slow step can publish progress after a new run has already started; the
	// generation is what lets those late events be dropped instead of drawn onto
	// the new run's curve.
	gen uint64
}

// observerFor returns an observer that ignores progress from a superseded run.
type observerFor struct {
	s   *Server
	gen uint64
}

func (o observerFor) OnProgress(p train.Progress) {
	o.s.runMu.RLock()
	current := o.s.run.gen
	o.s.runMu.RUnlock()
	if current != o.gen {
		return
	}
	o.s.OnProgress(p)
}

// Runnable enables starting runs from the UI.
//
// Off by default: a Server constructed around a model someone else is training
// has no business replacing it, and the /run page would be lying about what the
// button does. cmd/serve turns it on, since its dashboard owns the process.
func (s *Server) Runnable(corpusDir string) {
	s.runMu.Lock()
	defer s.runMu.Unlock()
	s.canRun = true
	s.corpusDir = corpusDir
}

// SetCheckpointDir sets where checkpoints are saved and listed.
//
// Separate from Runnable because the two permissions are different: a dashboard
// attached to someone else's run should still be able to save and inspect
// checkpoints, even though it may not start runs of its own.
func (s *Server) SetCheckpointDir(dir string) {
	s.runMu.Lock()
	defer s.runMu.Unlock()
	s.ckptDir = dir
}

// SetPendingSpec pre-fills the run form without starting anything.
//
// It exists so the form opens on a runnable configuration rather than an empty
// one: cmd/serve seeds it with the defaults, and a page that has to be filled in
// from scratch before anything can happen is a worse way in than one that is
// already valid and only needs adjusting.
func (s *Server) SetPendingSpec(spec runner.Spec) {
	s.runMu.Lock()
	defer s.runMu.Unlock()
	if s.run.state == "" || s.run.state == StateIdle {
		s.run.spec = spec
		s.run.state = StateIdle
	}
}

// CanRun reports whether this server may start runs.
func (s *Server) CanRun() bool {
	s.runMu.RLock()
	defer s.runMu.RUnlock()
	return s.canRun
}

// RunStatus is a snapshot of the current run for rendering.
type RunStatus struct {
	State   string
	Spec    runner.Spec
	Err     string
	Kind    string
	Label   string
	Elapsed time.Duration
	Active  bool // building or running: a stop button makes sense

	// TokenizerName and VocabSize describe the tokenizer the run actually built,
	// which the spec does not determine. BPE stops merging once no pair occurs
	// twice, so a request for 1024 merges on a small corpus can quietly become 69
	// — and the vocabulary is then mostly byte tokens the corpus never uses.
	// Reporting the requested figure would hide exactly the case worth noticing.
	// Empty until a run has been built.
	TokenizerName string
	VocabSize     int
}

// Busy reports whether some other kind of job holds the slot.
//
// Every page that can start work asks this, so that a button which cannot
// possibly succeed is disabled with a reason rather than offered and then
// refused.
func (st RunStatus) Busy(kind string) bool {
	return st.Active && st.Kind != "" && st.Kind != kind
}

// Status returns the current run status.
func (s *Server) Status() RunStatus {
	s.runMu.RLock()
	defer s.runMu.RUnlock()
	st := RunStatus{
		State: s.run.state, Spec: s.run.spec, Err: s.run.err,
		Kind: s.run.kind, Label: s.run.label,
	}
	if st.State == "" {
		st.State = StateIdle
	}
	if st.Kind == "" {
		st.Kind = JobTrain
	}
	// Taken from the built run rather than the spec, and not while building: until
	// install swaps it in, s.built still points at the previous run's tokenizer,
	// and a banner describing the run that just ended is worse than one that waits.
	if s.built != nil && st.State != StateBuilding {
		st.TokenizerName = s.built.Tok.Name()
		st.VocabSize = s.built.Tok.VocabSize()
	}
	if !s.run.started.IsZero() {
		st.Elapsed = time.Since(s.run.started)
	}
	st.Active = st.State == StateBuilding || st.State == StateRunning || st.State == StateStopping
	return st
}

// StartRun stops whatever is running and starts a new run from spec.
//
// Returns as soon as the run is accepted; building and training happen on a
// goroutine. A spec that cannot be validated is rejected synchronously so the
// form can report it, but a failure during building — a corpus that tokenizes
// too small for the context, say — surfaces through the status instead, because
// it is not known until the expensive work has been done.
func (s *Server) StartRun(spec runner.Spec) error {
	if !s.CanRun() {
		return fmt.Errorf("this dashboard is attached to a run started elsewhere and cannot start its own")
	}
	// Validated here rather than inside the job, because a spec that cannot run is
	// the form's problem and the form is still waiting for this response. Failures
	// that only appear during building surface through the status instead.
	if err := spec.Validate(); err != nil {
		return err
	}
	corpusDir := s.CorpusDir()
	return s.startJob(JobTrain, "", spec, func(ctx context.Context, gen uint64) {
		s.execute(ctx, spec, corpusDir, gen)
	})
}

// startJob claims the single job slot and launches fn on a goroutine.
//
// Shared by training, fine-tuning and the tokenizer study so that all three go
// through the same stop-the-previous-one handshake. The alternative — each
// starting its own goroutine and hoping — produces two trainers on one CPU, each
// reporting into the same dashboard, which looks like a bug in the trainer rather
// than a bug here.
func (s *Server) startJob(kind, label string, spec runner.Spec, fn func(context.Context, uint64)) error {
	if !s.CanRun() {
		return fmt.Errorf("this dashboard is attached to a run started elsewhere and cannot start its own")
	}

	// Stop the previous job and wait for it to actually exit. Without the wait,
	// two training loops would briefly share the CPU and both would report
	// progress into the same dashboard.
	s.stopAndWait()

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})

	s.runMu.Lock()
	gen := s.run.gen + 1
	// Only a training run owns the spec. Fine-tuning and the study have their own
	// parameters and pass a near-empty one, and letting that overwrite the stored
	// spec wiped the run form: every field it remembered came back as a zero,
	// which then failed the form's own minimums and disabled the Start button.
	if kind != JobTrain {
		spec = s.run.spec
	}
	s.run = runState{
		state: StateBuilding, spec: spec, started: time.Now(),
		kind: kind, label: label,
		cancel: cancel, done: done, gen: gen,
	}
	s.runMu.Unlock()

	// One job at a time, so the dashboard shows one job: history from the previous
	// one would otherwise be drawn as though it belonged to this one.
	s.resetHistory()
	s.broadcastStatus()

	go func() {
		defer close(done)
		fn(ctx, gen)
	}()
	return nil
}

// CorpusDir reports where corpora are read from and written to.
func (s *Server) CorpusDir() string {
	s.runMu.RLock()
	defer s.runMu.RUnlock()
	return s.corpusDir
}

// CheckpointDir reports where checkpoints are read from and written to.
func (s *Server) CheckpointDir() string {
	s.runMu.RLock()
	defer s.runMu.RUnlock()
	if s.ckptDir == "" {
		return "runs"
	}
	return s.ckptDir
}

// builtRun returns the run currently installed, or nil if the live model came
// from a checkpoint rather than from training in this process.
func (s *Server) builtRun() *runner.Run {
	s.runMu.RLock()
	defer s.runMu.RUnlock()
	return s.built
}

// loadedName is the checkpoint the live model was loaded from, if any.
func (s *Server) loadedName() string {
	s.runMu.RLock()
	defer s.runMu.RUnlock()
	return s.loadedCkpt
}

// installBundle makes a saved checkpoint the live model.
//
// The built run is cleared: the trainer that would otherwise still be attached
// belongs to a different set of weights, and leaving it would let a Save write
// optimiser moments that do not correspond to the model beside them.
func (s *Server) installBundle(name string, b *ckpt.Bundle) {
	s.runMu.Lock()
	s.opts.Model = b.Model
	s.opts.Tokenizer = b.Tok
	s.opts.Config = b.Meta.Config
	s.built = nil
	s.loadedCkpt = name
	// The corpus is left alone. A checkpoint does not carry the text it was
	// trained on, and inventing one would make the dashboard's corpus line a
	// guess rather than a fact.
	s.runMu.Unlock()

	// A base model rendered into the chat UI answers as both parties. Detaching
	// the template makes the page say so instead.
	s.mu.Lock()
	s.chatTmpl = nil
	s.mu.Unlock()

	s.resetHistory()
	s.broadcastStatus()
}

// execute builds and trains, off the request path.
func (s *Server) execute(ctx context.Context, spec runner.Spec, corpusDir string, gen uint64) {
	built, err := runner.Build(spec, corpusDir)
	if err != nil {
		s.finish(gen, StateFailed, err.Error())
		return
	}
	// Cancelling during the build is common — building is the slow part — so
	// check before installing a model nobody asked for any more.
	select {
	case <-ctx.Done():
		s.finish(gen, StateStopped, "")
		return
	default:
	}

	if !s.install(gen, built) {
		return // a newer run took over while this one was building
	}

	s.runMu.Lock()
	if s.run.gen == gen && s.run.state == StateBuilding {
		s.run.state = StateRunning
	}
	s.runMu.Unlock()
	s.broadcastStatus()

	built.Trainer.Observer = observerFor{s: s, gen: gen}
	runErr := built.Trainer.Run(ctx)

	switch {
	case runErr == context.Canceled:
		s.finish(gen, StateStopped, "")
	case runErr != nil:
		s.finish(gen, StateFailed, runErr.Error())
	default:
		s.finish(gen, StateFinished, "")
	}
}

// StopRun cancels the current run. Safe to call when nothing is running.
//
// Cancellation is only noticed between steps, so the run does not stop the
// instant the button is pressed. The intermediate state exists so the banner can
// say "Stopping" rather than continuing to claim it is training — which is what
// it did, for as long as a step takes.
func (s *Server) StopRun() {
	s.runMu.Lock()
	cancel := s.run.cancel
	if s.run.state == StateBuilding || s.run.state == StateRunning {
		s.run.state = StateStopping
	}
	s.runMu.Unlock()
	if cancel != nil {
		cancel()
		s.broadcastStatus()
	}
}

// stopAndWait cancels the current run and blocks until its goroutine exits.
func (s *Server) stopAndWait() {
	s.runMu.Lock()
	cancel, done := s.run.cancel, s.run.done
	s.runMu.Unlock()
	if cancel == nil {
		return
	}
	cancel()
	if done != nil {
		select {
		case <-done:
		case <-time.After(30 * time.Second):
			// A step that will not return should not wedge the UI forever. The
			// old goroutine is left to finish on its own; its progress events are
			// dropped because the generation counter has moved on.
		}
	}
}

// finish records a terminal state, unless a newer run has already taken over —
// a stopped run reporting "stopped" must not overwrite the banner of the run
// that replaced it.
func (s *Server) finish(gen uint64, state, errMsg string) {
	s.runMu.Lock()
	superseded := s.run.gen != gen
	if !superseded {
		s.run.state = state
		s.run.err = errMsg
		s.run.cancel = nil
	}
	s.runMu.Unlock()
	if !superseded {
		s.broadcastStatus()
	}
}

// install swaps in the newly built run's model, tokenizer and corpus.
//
// The pointers are guarded because the playground and chat handlers read them
// from other goroutines; without the lock, a swap mid-request is a torn read of
// an interface value, which is a crash rather than a stale answer.
//
// The weights those pointers lead to are a different matter: generating from a
// model while training mutates it reads values mid-update. That is deliberate —
// watching the model improve while it trains is the point of the playground —
// and it is why the sample you get during a run is a snapshot of a moving
// target rather than a consistent one.
func (s *Server) install(gen uint64, built *runner.Run) bool {
	s.runMu.Lock()
	if s.run.gen != gen {
		s.runMu.Unlock()
		return false
	}
	s.opts.Model = built.Model
	s.opts.Tokenizer = built.Tok
	s.opts.Corpus = built.Corpus
	s.opts.Config = built.ModelCfg
	s.built = built
	s.runMu.Unlock()

	// Taken separately rather than nested, so there is only ever one lock held at
	// a time and no ordering to get wrong. A model trained from scratch is not
	// the chat model the old template was built for; leaving it attached would
	// render a chat UI over a base model.
	s.mu.Lock()
	s.chatTmpl = nil
	s.mu.Unlock()
	return true
}

// allowedTokens returns the mask of ids the live model was trained to produce,
// or nil when that cannot be established.
//
// Only a run built in this process knows which ids its corpus contained, and the
// mask is only valid for the tokenizer it was computed from. A checkpoint loaded
// from disk carries neither its corpus nor its token counts, and a fine-tuned
// chat model has a tokenizer of its own — so the identity check is what stops a
// mask built for one vocabulary being applied to a different one, where it would
// ban perfectly good tokens.
func (s *Server) allowedTokens() []bool {
	s.runMu.RLock()
	defer s.runMu.RUnlock()
	if s.built == nil || s.opts.Tokenizer != s.built.Tok {
		return nil
	}
	return s.built.Allowed
}

// snapshotOpts returns the current model/tokenizer/corpus under lock.
func (s *Server) snapshotOpts() Options {
	s.runMu.RLock()
	defer s.runMu.RUnlock()
	return s.opts
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

type runPageData struct {
	dashboardData
	Spec    runner.Spec
	Corpora []string
	Status  RunStatus
	CanRun  bool
	Limits  map[string]int
}

func (s *Server) handleRunPage(w http.ResponseWriter, r *http.Request) {
	s.runMu.RLock()
	dir, canRun := s.corpusDir, s.canRun
	spec := s.run.spec
	s.runMu.RUnlock()

	// Steps rather than Corpus decides whether a spec has ever been filled in.
	// Corpus is the one field another kind of job legitimately sets, so testing it
	// alone once let a spec that was otherwise all zeros through to the form.
	if spec.Steps == 0 {
		spec = runner.Default()
	}
	corpora := runner.Corpora(dir)
	// Default to a corpus that exists, so the form is runnable on first load
	// rather than pre-filled with a name that was never fetched.
	if !contains(corpora, spec.Corpus) && len(corpora) > 0 {
		spec.Corpus = corpora[0]
	}

	s.render(w, "run.html", runPageData{
		dashboardData: s.baseData("run", "New run"),
		Spec:          spec,
		Corpora:       corpora,
		Status:        s.Status(),
		CanRun:        canRun,
		Limits: map[string]int{
			"layers": runner.MaxLayers, "heads": runner.MaxHeads, "embd": runner.MaxEmbd,
			"context": runner.MaxContext, "batch": runner.MaxBatch, "steps": runner.MaxSteps,
			"merges": runner.MaxMerges,
		},
	})
}

func (s *Server) handleRunStart(w http.ResponseWriter, r *http.Request) {
	spec := specFromForm(r, s.Status().Spec)
	w.Header().Set("Content-Type", "text/html; charset=utf-8")

	if err := s.StartRun(spec); err != nil {
		fmt.Fprintf(w, `<div class="run-status bad"><b>Cannot start:</b> %s</div>`,
			html.EscapeString(err.Error()))
		return
	}
	fmt.Fprint(w, s.statusFragment(s.Status()))
}

func (s *Server) handleRunStop(w http.ResponseWriter, r *http.Request) {
	s.StopRun()
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	fmt.Fprint(w, s.statusFragment(s.Status()))
}

func (s *Server) handleRunStatus(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	fmt.Fprint(w, s.statusFragment(s.Status()))
}

// statusFragment renders the run banner, swapped in over SSE as the state moves.
func (s *Server) statusFragment(st RunStatus) string {
	var b strings.Builder
	class, label := "run-status", ""
	switch st.State {
	case StateBuilding:
		class, label = "run-status busy", "Building — loading the corpus and training the tokenizer"
	case StateRunning:
		class, label = "run-status busy", "Training"
	case StateStopping:
		class, label = "run-status busy", "Stopping — the run halts after the current step"
	case StateFinished:
		class, label = "run-status good", "Finished"
	case StateStopped:
		class, label = "run-status", "Stopped"
	case StateFailed:
		class, label = "run-status bad", "Failed"
	default:
		class, label = "run-status", "No run yet"
	}

	fmt.Fprintf(&b, `<div class="%s"><span class="run-dot"></span><b>%s</b>`, class, html.EscapeString(label))
	if st.State != StateIdle {
		// The tokenizer as built, not as asked for. See RunStatus.TokenizerName.
		tok := st.Spec.Tokenizer
		if st.TokenizerName != "" {
			tok = st.TokenizerName
		}
		if st.VocabSize > 0 {
			tok = fmt.Sprintf("%s, %d vocab", tok, st.VocabSize)
		}
		// Deliberately no elapsed time here. This banner is only re-rendered when
		// the state changes, so a duration in it would freeze at whatever it was
		// when the run started — and the metrics panel already carries a live one.
		fmt.Fprintf(&b, ` <span class="muted">%s &middot; %s &middot; %d steps &middot; %d&times;%d, %d layers</span>`,
			html.EscapeString(st.Spec.Corpus), html.EscapeString(tok),
			st.Spec.Steps, st.Spec.NEmbd, st.Spec.Context, st.Spec.NLayer)
	}
	if st.Err != "" {
		fmt.Fprintf(&b, `<div class="run-err">%s</div>`, html.EscapeString(st.Err))
	}
	b.WriteString(`</div>`)
	return b.String()
}

// specFromForm reads a spec from posted form values, falling back to the
// previous value for anything absent or unparseable.
//
// Falling back rather than erroring: a blank field should mean "leave it alone",
// and a browser that omits an unchecked checkbox should not be treated as a bad
// request. Values that are present but out of range are caught by Validate,
// which can describe them properly.
func specFromForm(r *http.Request, base runner.Spec) runner.Spec {
	s := base
	if s.Corpus == "" {
		s = runner.Default()
	}
	str := func(name, cur string) string {
		if v := strings.TrimSpace(r.FormValue(name)); v != "" {
			return v
		}
		return cur
	}
	num := func(name string, cur int) int {
		v := strings.TrimSpace(r.FormValue(name))
		if v == "" {
			return cur
		}
		n, err := strconv.Atoi(v)
		if err != nil {
			return cur
		}
		return n
	}
	flt := func(name string, cur float64) float64 {
		v := strings.TrimSpace(r.FormValue(name))
		if v == "" {
			return cur
		}
		f, err := strconv.ParseFloat(v, 64)
		if err != nil {
			return cur
		}
		return f
	}
	// An unchecked checkbox is simply absent from the form, so its value cannot
	// be read the same way as the others: presence is the value.
	boolean := func(name string) bool { return r.FormValue(name) != "" }

	s.Corpus = str("corpus", s.Corpus)
	s.Tokenizer = str("tokenizer", s.Tokenizer)
	s.Merges = num("merges", s.Merges)
	s.PreTokenize = boolean("pretok")
	s.WordVocab = num("wordvocab", s.WordVocab)

	s.NLayer = num("layers", s.NLayer)
	s.NHead = num("heads", s.NHead)
	s.NEmbd = num("embd", s.NEmbd)
	s.Context = num("context", s.Context)
	s.Dropout = flt("dropout", s.Dropout)
	s.TieWeights = boolean("tie")
	s.Norm = str("norm", s.Norm)
	s.Activation = str("activation", s.Activation)

	s.Steps = num("steps", s.Steps)
	s.Batch = num("batch", s.Batch)
	s.LR = flt("lr", s.LR)
	s.WeightDecay = flt("wd", s.WeightDecay)
	s.EvalEvery = num("evalevery", s.EvalEvery)
	s.SampleEvery = num("sampleevery", s.SampleEvery)
	if v := num("seed", int(s.Seed)); v >= 0 {
		s.Seed = uint64(v)
	}
	return s
}

func contains(list []string, want string) bool {
	for _, v := range list {
		if v == want {
			return true
		}
	}
	return false
}

// resetHistory clears the metrics, curve and samples for a new run.
func (s *Server) resetHistory() {
	s.mu.Lock()
	s.history = nil
	s.samples = nil
	s.latest = train.Progress{}
	s.lastEval = train.Progress{}
	s.finished = false
	s.started = time.Now()
	s.mu.Unlock()
}
