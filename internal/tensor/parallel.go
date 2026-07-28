package tensor

import (
	"runtime"
	"sync"
)

// Workers is the number of goroutines parallel kernels fan out to. It defaults
// to GOMAXPROCS and is settable so benchmarks can measure single-threaded
// throughput without the process-wide side effects of runtime.GOMAXPROCS.
var Workers = runtime.GOMAXPROCS(0)

// minChunk is the smallest number of units of work worth handing to its own
// goroutine.
//
// Goroutine creation plus WaitGroup synchronisation costs on the order of a
// microsecond. Below this threshold that overhead dominates and parallelising
// makes things slower — measurably so for the small tensors in a toy model,
// where a naive "always parallelise" policy can cost more than it saves.
const minChunk = 512

// Parallel splits [0, n) into contiguous chunks and runs fn on each
// concurrently, returning once all chunks are done. It is suitable for
// elementwise work, where one unit is one float.
//
// fn must be safe to call from multiple goroutines, which in practice means
// each call may only write to the portion of the output owned by its [lo, hi)
// range. Every kernel in this package is structured so that ranges partition
// the output, so no locking is ever needed.
//
// Do not nest Parallel inside fn: the inner calls would each fan out again,
// producing Workers^2 goroutines and thrashing the scheduler. Parallelise the
// outermost loop that has enough work, and keep the inner loops serial.
func Parallel(n int, fn func(lo, hi int)) {
	ParallelChunk(n, minChunk, fn)
}

// ParallelChunk is Parallel with an explicit minimum chunk size, for callers
// whose unit of work is much larger than one float.
//
// Matmul is the motivating case: it parallelises over rows of the output, and a
// single row is N*K multiply-adds. Applying the elementwise threshold of 512
// units there would refuse to use more than one core on any matrix with fewer
// than 1024 rows — which is most of ours. The right threshold depends on work
// per unit, so the caller has to supply it.
func ParallelChunk(n, minChunk int, fn func(lo, hi int)) {
	if n <= 0 {
		return
	}
	if minChunk < 1 {
		minChunk = 1
	}
	w := Workers
	if w > 1 && n >= minChunk*2 {
		// Cap workers so each gets at least minChunk units.
		if max := n / minChunk; w > max {
			w = max
		}
	} else {
		w = 1
	}
	if w <= 1 {
		fn(0, n)
		return
	}

	// Distribute the remainder across the first chunks rather than dumping it
	// all on the last worker, which would leave one goroutine straggling.
	base, rem := n/w, n%w
	var wg sync.WaitGroup
	wg.Add(w)
	lo := 0
	for i := 0; i < w; i++ {
		size := base
		if i < rem {
			size++
		}
		hi := lo + size
		go func(lo, hi int) {
			defer wg.Done()
			fn(lo, hi)
		}(lo, hi)
		lo = hi
	}
	wg.Wait()
}

// ParallelSerial runs fn over the whole range on the calling goroutine. It
// exists so benchmarks can compare a kernel against itself with parallelism
// removed, isolating the speedup that comes from threads alone.
func ParallelSerial(n int, fn func(lo, hi int)) {
	if n > 0 {
		fn(0, n)
	}
}
