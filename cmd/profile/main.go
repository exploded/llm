// Command profile measures where training time goes.
//
//	go run ./cmd/profile
//	go run ./cmd/profile -cpuprofile cpu.prof && go tool pprof -top cpu.prof
//	go run ./cmd/profile -scaling
package main

import (
	"flag"
	"fmt"
	"os"

	"github.com/exploded/llm/internal/nn"
	"github.com/exploded/llm/internal/tensor"
	"github.com/exploded/llm/internal/train"
)

func main() {
	var (
		layers     = flag.Int("layers", 4, "transformer layers")
		embd       = flag.Int("embd", 128, "embedding width")
		block      = flag.Int("context", 128, "context length")
		vocab      = flag.Int("vocab", 1280, "vocabulary size")
		batch      = flag.Int("batch", 16, "batch size")
		iterations = flag.Int("iterations", 10, "steps to average over")
		cpuProfile = flag.String("cpuprofile", "", "write a pprof CPU profile here")
		heapProf   = flag.String("memprofile", "", "write a pprof heap profile here")
		scaling    = flag.Bool("scaling", false, "measure throughput against worker count")
	)
	flag.Parse()

	cfg := nn.Config{
		VocabSize: *vocab, BlockSize: *block, NLayer: *layers, NHead: 4, NEmbd: *embd,
		Dropout: 0.1, TieWeights: true, Norm: "rms", Activation: "gelu",
	}
	model := nn.NewGPT(cfg, 1)

	if *cpuProfile != "" {
		stop, err := train.StartCPUProfile(*cpuProfile)
		if err != nil {
			fatal("%v", err)
		}
		defer stop()
	}

	if *scaling {
		runScaling(model, *batch, *block, *iterations)
		return
	}

	train.ReportProfile(os.Stdout, model, *batch, *block, *iterations)

	if *heapProf != "" {
		if err := train.WriteHeapProfile(*heapProf); err != nil {
			fatal("%v", err)
		}
		fmt.Printf("\nheap profile written to %s\n", *heapProf)
	}
	if *cpuProfile != "" {
		fmt.Printf("CPU profile written to %s — inspect with:\n  go tool pprof -top %s\n",
			*cpuProfile, *cpuProfile)
	}
}

// runScaling measures throughput against worker count.
//
// The interesting question is where the curve flattens. Matmul alone scaled almost
// linearly (see the M1 results), but a full training step also does normalisation,
// softmax, activations and the optimiser — all memory-bandwidth bound — so the
// whole-step curve should flatten earlier than the kernel benchmark did. Where it
// flattens is where extra cores stop buying anything, and that is the number that
// decides whether a bigger machine would help.
func runScaling(model *nn.GPT, batch, seq, iterations int) {
	saved := tensor.Workers
	defer func() { tensor.Workers = saved }()

	fmt.Printf("%-9s %11s %12s %10s\n", "workers", "step", "tokens/s", "speedup")
	fmt.Println("--------------------------------------------")

	var base float64
	for _, w := range []int{1, 2, 4, 8, 16} {
		tensor.Workers = w
		t := train.ProfileStep(model, batch, seq, iterations, 1)
		tps := float64(batch*seq) / t.Total.Seconds()
		if w == 1 {
			base = tps
		}
		fmt.Printf("%-9d %11s %12.0f %9.2fx\n", w, t.Total.Round(1e6), tps, tps/base)
	}
	fmt.Println("\nWhere this curve flattens is where extra cores stop buying anything.")
}

func fatal(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "profile: "+format+"\n", args...)
	os.Exit(1)
}
