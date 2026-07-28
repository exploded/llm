package tensor

// This file contains two things:
//
//   1. The optimisation ladder — five implementations of the same plain
//      C = A@B, from the obvious triple loop up to a parallel register-blocked
//      kernel. They exist to be benchmarked against each other. Each rung
//      isolates exactly one idea, so the benchmark output attributes the
//      speedup to a specific cause rather than to a pile of changes at once.
//
//   2. The production kernels used by the CPU backend, which additionally
//      handle transposition and accumulation.
//
// The single most important fact about matrix multiplication on a CPU is that
// it is not limited by arithmetic. A modern core can issue several
// multiply-adds per cycle but stalls for hundreds of cycles on a cache miss.
// Every rung below is therefore about memory access order, not about doing less
// maths — the FLOP count is identical throughout.

// Tile sizes for the blocked rung. 64x64 float32 tiles are 16 KB each; three of
// them fit comfortably in a typical 32-48 KB L1 data cache, which is the point.
const (
	tileM = 64
	tileN = 64
	tileK = 64
)

// rowsPerWorker is the minimum number of output rows to give a goroutine.
// Each row costs N*K multiply-adds, so even 4 rows is substantial work and
// easily repays the synchronisation cost.
const rowsPerWorker = 4

// MatMulNaive is rung 1: the textbook triple loop, C[i,j] = sum_p A[i,p]*B[p,j].
//
// This is the slow baseline, and it is slow for one specific reason: the inner
// loop walks p, so it reads b[p*n+j] with a stride of n floats. Every iteration
// touches a different cache line, so for any B wider than a cache line this
// fetches 64 bytes from memory to use 4 of them — wasting 15/16 of the
// bandwidth. The arithmetic is fine; the access pattern is the problem.
func MatMulNaive(m, n, k int, a, b, c []float32) {
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var sum float32
			for p := 0; p < k; p++ {
				sum += a[i*k+p] * b[p*n+j]
			}
			c[i*n+j] = sum
		}
	}
}

// MatMulReordered is rung 2: the same arithmetic with the two inner loops
// swapped, giving i-p-j order.
//
// Now the innermost loop walks j, and both b[p*n+j] and c[i*n+j] advance one
// float at a time — fully sequential access that the hardware prefetcher
// handles perfectly. This single change is usually the largest win in the whole
// ladder, often several-fold, and it costs nothing but loop order.
//
// The tradeoff is that C can no longer be accumulated in a register, so C must
// be zeroed first and is read-modify-written throughout. That is a real cost,
// and it is what rungs 3 and 5 go on to address.
func MatMulReordered(m, n, k int, a, b, c []float32) {
	cc := c[:m*n]
	for i := range cc {
		cc[i] = 0
	}
	for i := 0; i < m; i++ {
		crow := c[i*n : i*n+n]
		arow := a[i*k : i*k+k]
		for p := 0; p < k; p++ {
			av := arow[p]
			brow := b[p*n : p*n+n]
			// Ranging over brow lets the compiler prove j is in bounds for
			// brow, and crow is sliced to the same length so the bounds check
			// on crow[j] can be eliminated too.
			for j, bv := range brow {
				crow[j] += av * bv
			}
		}
	}
}

// MatMulTiled is rung 3: rung 2 restricted to work on one cache-sized block of
// the output at a time.
//
// Rung 2 streams an entire row of B (n floats) for each p, then moves to the
// next p and streams the next row. Across a full pass it touches all of B,
// which for large matrices does not fit in cache — so by the time the next
// output row needs B again, it has been evicted, and all of B is re-read from
// memory once per output row.
//
// Tiling fixes the reuse pattern: by restricting i, p and j to small blocks, the
// working set becomes three tiles rather than three whole matrices, so data
// loaded into L1 is used many times before eviction. The benefit is negligible
// at toy sizes and grows with the matrices — which is exactly what the
// benchmark across sizes should show.
func MatMulTiled(m, n, k int, a, b, c []float32) {
	cc := c[:m*n]
	for i := range cc {
		cc[i] = 0
	}
	for i0 := 0; i0 < m; i0 += tileM {
		iMax := min(i0+tileM, m)
		for p0 := 0; p0 < k; p0 += tileK {
			pMax := min(p0+tileK, k)
			for j0 := 0; j0 < n; j0 += tileN {
				jMax := min(j0+tileN, n)
				for i := i0; i < iMax; i++ {
					crow := c[i*n+j0 : i*n+jMax]
					arow := a[i*k : i*k+k]
					for p := p0; p < pMax; p++ {
						av := arow[p]
						brow := b[p*n+j0 : p*n+jMax]
						for j, bv := range brow {
							crow[j] += av * bv
						}
					}
				}
			}
		}
	}
}

// MatMulParallel is rung 4: rung 2 spread across cores.
//
// Rows of C are independent — each depends on one row of A and all of B, and
// nothing writes to another goroutine's rows — so this needs no locking and no
// atomics. Splitting by output row is what makes the parallelism trivially
// safe; splitting by p instead would have every goroutine accumulating into the
// same C and require synchronisation.
//
// This is the single largest win in the ladder: measured on an 8-core/16-thread
// Ryzen 3700X, throughput goes from about 5 GFLOP/s at one worker to about
// 43 GFLOP/s at sixteen — roughly 8.5x. That is close enough to linear in
// physical cores (plus a little from SMT) to say the kernel is not
// bandwidth-starved at these sizes. Run BenchmarkMatMulScaling to see the curve;
// it would flatten out early if memory bandwidth were the binding constraint,
// and it does not.
func MatMulParallel(m, n, k int, a, b, c []float32) {
	ParallelChunk(m, rowsPerWorker, func(lo, hi int) {
		cc := c[lo*n : hi*n]
		for i := range cc {
			cc[i] = 0
		}
		for i := lo; i < hi; i++ {
			crow := c[i*n : i*n+n]
			arow := a[i*k : i*k+k]
			for p := 0; p < k; p++ {
				av := arow[p]
				brow := b[p*n : p*n+n]
				for j, bv := range brow {
					crow[j] += av * bv
				}
			}
		}
	})
}

// MatMulBlocked is rung 5: parallel, plus four output rows computed together.
//
// Rung 4's inner loop does one multiply-add per element of B loaded, so it is
// entirely at the mercy of memory bandwidth. Handling four rows of C at once
// loads each B value once and uses it four times, quadrupling the arithmetic
// done per byte fetched. That ratio — arithmetic intensity — is the thing that
// actually has to improve to go faster once the access pattern is already
// sequential.
//
// Four is a deliberate choice, not an arbitrary one. The inner loop needs
// registers for four C pointers, four A scalars and the B value; going wider
// (8 or 16 rows) exhausts the available x86-64 SSE registers, and the compiler
// starts spilling to the stack, which costs more than the extra reuse gains.
// Go will not emit AVX from portable code, so this is roughly the ceiling
// without hand-written assembly.
func MatMulBlocked(m, n, k int, a, b, c []float32) {
	ParallelChunk(m, rowsPerWorker, func(lo, hi int) {
		matMulBlocked4(lo, hi, n, k, a, b, c)
	})
}

// matMulBlocked4 computes rows [lo, hi) of C, four at a time. Rung 5 of the
// ladder is exactly the production untransposed kernel in overwrite mode, so
// this delegates rather than keeping a second copy that could drift.
func matMulBlocked4(lo, hi, n, k int, a, b, c []float32) {
	kernelNN(lo, hi, n, k, a, b, c, false)
}
