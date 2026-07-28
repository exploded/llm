package train

import (
	"fmt"
	"io"
	"os"
	"runtime"
	"runtime/pprof"
	"sort"
	"time"

	"github.com/exploded/llm/internal/autograd"
	"github.com/exploded/llm/internal/nn"
	"github.com/exploded/llm/internal/optim"
	"github.com/exploded/llm/internal/rng"
	"github.com/exploded/llm/internal/tensor"
)

// Profiling helpers.
//
// The point of having these in the project rather than reaching for external
// tooling is that "where does the time go?" should be answerable in one command.
// The answer is rarely where intuition says — see the phase breakdown below, which
// measures the parts separately rather than inferring them from a flame graph.

// StartCPUProfile begins CPU profiling, returning a function to stop it.
func StartCPUProfile(path string) (stop func(), err error) {
	f, err := os.Create(path)
	if err != nil {
		return nil, fmt.Errorf("train: creating profile: %w", err)
	}
	if err := pprof.StartCPUProfile(f); err != nil {
		f.Close()
		return nil, fmt.Errorf("train: starting profile: %w", err)
	}
	return func() {
		pprof.StopCPUProfile()
		f.Close()
	}, nil
}

// WriteHeapProfile captures a heap snapshot.
func WriteHeapProfile(path string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	runtime.GC() // so the profile reflects live data rather than garbage
	return pprof.WriteHeapProfile(f)
}

// PhaseTiming breaks one training step into its parts.
type PhaseTiming struct {
	Forward   time.Duration
	Backward  time.Duration
	Optimizer time.Duration
	Total     time.Duration
}

// Fraction returns each phase as a percentage of the total.
func (p PhaseTiming) Fraction() (fwd, bwd, opt float64) {
	if p.Total == 0 {
		return 0, 0, 0
	}
	t := float64(p.Total)
	return 100 * float64(p.Forward) / t, 100 * float64(p.Backward) / t, 100 * float64(p.Optimizer) / t
}

// ProfileStep times the phases of a training step, averaged over several
// iterations.
//
// Measuring the phases separately rather than reading them off a profile is worth
// the small amount of code: a flame graph attributes time to functions, and the
// same matmul kernel runs in both the forward and backward pass, so the split that
// actually matters for optimisation decisions is invisible there.
//
// The expected shape is roughly 1:2 forward to backward — backward computes two
// gradients per matmul where forward computes one product — with the optimiser a
// few percent. A measurement far from that points at something specific: an
// oversized optimiser share means the model is too small for its parameter count,
// and a forward share above a third usually means activations are being copied
// more than necessary.
func ProfileStep(m *nn.GPT, batch, seq, iterations int, seed uint64) PhaseTiming {
	params := optim.ToParams(m.Params())
	opt := optim.New(params, optim.Config{LR: 1e-4})
	r := rng.New(seed)

	ids := make([]int, batch*seq)
	targets := make([]int, batch*seq)
	for i := range ids {
		ids[i] = r.Intn(m.Cfg.VocabSize)
		targets[i] = r.Intn(m.Cfg.VocabSize)
	}

	var t PhaseTiming
	// One untimed iteration first, so allocation of the tape's buffers and any
	// lazy initialisation does not land in the measurement.
	warm := autograd.NewTape()
	warmLoss := warm.CrossEntropy(m.Forward(warm, ids, batch, seq, r), targets)
	warm.Backward(warmLoss)
	opt.ZeroGrad()

	for i := 0; i < iterations; i++ {
		start := time.Now()

		opt.ZeroGrad()
		tp := autograd.NewTape()
		loss := tp.CrossEntropy(m.Forward(tp, ids, batch, seq, r), targets)
		fwdEnd := time.Now()

		tp.Backward(loss)
		bwdEnd := time.Now()

		optim.ClipGradNorm(params, 1.0)
		opt.Step(1e-4)
		end := time.Now()

		t.Forward += fwdEnd.Sub(start)
		t.Backward += bwdEnd.Sub(fwdEnd)
		t.Optimizer += end.Sub(bwdEnd)
		t.Total += end.Sub(start)
	}
	n := time.Duration(iterations)
	return PhaseTiming{
		Forward: t.Forward / n, Backward: t.Backward / n,
		Optimizer: t.Optimizer / n, Total: t.Total / n,
	}
}

// ReportProfile prints a phase breakdown and throughput.
func ReportProfile(w io.Writer, m *nn.GPT, batch, seq, iterations int) {
	t := ProfileStep(m, batch, seq, iterations, 1)
	fwd, bwd, opt := t.Fraction()
	tokens := batch * seq

	fmt.Fprintf(w, "model      %d layers, %d embd, %d context, %s parameters\n",
		m.Cfg.NLayer, m.Cfg.NEmbd, m.Cfg.BlockSize, humanCount(m.NumParams()))
	fmt.Fprintf(w, "batch      %d sequences x %d tokens = %d tokens/step\n", batch, seq, tokens)
	fmt.Fprintf(w, "workers    %d\n\n", tensor.Workers)

	fmt.Fprintf(w, "  forward    %9s  %5.1f%%\n", round(t.Forward), fwd)
	fmt.Fprintf(w, "  backward   %9s  %5.1f%%\n", round(t.Backward), bwd)
	fmt.Fprintf(w, "  optimiser  %9s  %5.1f%%\n", round(t.Optimizer), opt)
	fmt.Fprintf(w, "  ---------------------------\n")
	fmt.Fprintf(w, "  step       %9s\n\n", round(t.Total))

	fmt.Fprintf(w, "throughput %.0f tokens/second\n", float64(tokens)/t.Total.Seconds())

	// Estimated arithmetic. The standard approximation for a transformer is
	// 6 * parameters * tokens for a forward and backward pass together: two FLOPs
	// per multiply-add in forward, and roughly twice that again in backward.
	flops := 6 * float64(m.NumParams()) * float64(tokens)
	fmt.Fprintf(w, "effective  %.1f GFLOP/s (6*params*tokens estimate)\n", flops/t.Total.Seconds()/1e9)

	ratio := float64(t.Backward) / float64(max64(int64(t.Forward), 1))
	fmt.Fprintf(w, "\nbackward/forward ratio %.2f — expect roughly 2, since backward computes\n"+
		"two gradients per matmul where forward computes one product.\n", ratio)
}

func max64(a, b int64) int64 {
	if a > b {
		return a
	}
	return b
}

func round(d time.Duration) string {
	switch {
	case d > time.Second:
		return fmt.Sprintf("%.2fs", d.Seconds())
	case d > time.Millisecond:
		return fmt.Sprintf("%.1fms", float64(d.Microseconds())/1000)
	}
	return fmt.Sprintf("%dus", d.Microseconds())
}

func humanCount(n int) string {
	switch {
	case n >= 1_000_000:
		return fmt.Sprintf("%.2fM", float64(n)/1e6)
	case n >= 1_000:
		return fmt.Sprintf("%.0fk", float64(n)/1e3)
	}
	return fmt.Sprintf("%d", n)
}

// SortedDurations is a helper for reporting, kept so callers can rank phases.
func SortedDurations(m map[string]time.Duration) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { return m[keys[i]] > m[keys[j]] })
	return keys
}
