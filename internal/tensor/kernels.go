package tensor

// Production matmul kernels: transposition- and accumulation-aware.
//
// Each of the four transposition cases gets its own loop nest, because each has
// a different memory access pattern and therefore a different optimal loop
// order. One general kernel with index arithmetic would be shorter and
// materially slower.
//
// Every kernel here is written as "compute output rows [lo, hi)", with no
// parallelism of its own. That shape is deliberate and it is what makes batched
// matmul possible: a 2D matmul parallelises over output rows and calls the
// kernel once per chunk, while a batched matmul parallelises over the batch and
// calls the kernel once per batch item with the full row range. If the kernels
// fanned out internally, the batched case would nest Parallel inside Parallel
// and spawn Workers² goroutines.
//
// All four accumulate when accum is set and overwrite otherwise. Accumulation is
// the common case in the backward pass, where a tensor feeding several consumers
// must sum their gradients.

// kernelNN computes rows [lo,hi) of C[.,n] = A[.,k] @ B[k,n].
//
// Loop order i-p-j keeps B and C sequential in the inner loop, and four output
// rows are computed together so each B value loaded is used four times.
func kernelNN(lo, hi, n, k int, a, b, c []float32, accum bool) {
	i := lo
	for ; i+4 <= hi; i += 4 {
		c0 := c[i*n : i*n+n]
		c1 := c[(i+1)*n : (i+1)*n+n]
		c2 := c[(i+2)*n : (i+2)*n+n]
		c3 := c[(i+3)*n : (i+3)*n+n]
		if !accum {
			for j := range c0 {
				c0[j], c1[j], c2[j], c3[j] = 0, 0, 0, 0
			}
		}
		a0 := a[i*k : i*k+k]
		a1 := a[(i+1)*k : (i+1)*k+k]
		a2 := a[(i+2)*k : (i+2)*k+k]
		a3 := a[(i+3)*k : (i+3)*k+k]
		for p := 0; p < k; p++ {
			v0, v1, v2, v3 := a0[p], a1[p], a2[p], a3[p]
			brow := b[p*n : p*n+n]
			for j, bv := range brow {
				c0[j] += v0 * bv
				c1[j] += v1 * bv
				c2[j] += v2 * bv
				c3[j] += v3 * bv
			}
		}
	}
	// Remainder rows, when the row count is not a multiple of four.
	for ; i < hi; i++ {
		crow := c[i*n : i*n+n]
		if !accum {
			for j := range crow {
				crow[j] = 0
			}
		}
		arow := a[i*k : i*k+k]
		for p := 0; p < k; p++ {
			av := arow[p]
			brow := b[p*n : p*n+n]
			for j, bv := range brow {
				crow[j] += av * bv
			}
		}
	}
}

// kernelNT computes rows [lo,hi) of C[.,n] = A[.,k] @ B[n,k]ᵀ, that is
// C[i,j] = dot(A row i, B row j).
//
// With B transposed, both operands of each dot product are contiguous rows, and
// the accumulator lives in a register rather than in memory, so no zeroing pass
// is needed even in overwrite mode.
//
// Contiguity alone is not enough, though, and this is worth stating because it
// is easy to assume otherwise. A plain dot-product loop here measured roughly
// half the throughput of the untransposed kernel, despite the nicer access
// pattern, because it did one multiply-add per value loaded. Handling four
// columns at once — each element of A's row loaded once and used against four
// rows of B, with four accumulators in registers — nearly doubled it.
// Arithmetic intensity, not contiguity, is the binding constraint once access is
// already sequential.
//
// This is the shape of a Linear layer whose weights are stored as [out, in], and
// of dA = dC @ Bᵀ in backward.
func kernelNT(lo, hi, n, k int, a, b, c []float32, accum bool) {
	for i := lo; i < hi; i++ {
		arow := a[i*k : i*k+k]
		crow := c[i*n : i*n+n]
		j := 0
		for ; j+4 <= n; j += 4 {
			b0 := b[j*k : j*k+k]
			b1 := b[(j+1)*k : (j+1)*k+k]
			b2 := b[(j+2)*k : (j+2)*k+k]
			b3 := b[(j+3)*k : (j+3)*k+k]
			var s0, s1, s2, s3 float32
			for p, av := range arow {
				s0 += av * b0[p]
				s1 += av * b1[p]
				s2 += av * b2[p]
				s3 += av * b3[p]
			}
			if accum {
				crow[j] += s0
				crow[j+1] += s1
				crow[j+2] += s2
				crow[j+3] += s3
			} else {
				crow[j] = s0
				crow[j+1] = s1
				crow[j+2] = s2
				crow[j+3] = s3
			}
		}
		for ; j < n; j++ {
			brow := b[j*k : j*k+k]
			var sum float32
			for p, av := range arow {
				sum += av * brow[p]
			}
			if accum {
				crow[j] += sum
			} else {
				crow[j] = sum
			}
		}
	}
}

// kernelTN computes rows [lo,hi) of C[m,n] = A[k,m]ᵀ @ B[k,n], that is
// C[i,j] = sum_p A[p,i]*B[p,j].
//
// This is the dB = Aᵀ@dC shape from the backward pass of a Linear layer, so it
// runs as often as the forward pass does.
//
// The awkwardness is that the reduction index p is the outer dimension of both
// inputs, so a p-outer order is what keeps B and C sequential — but that would
// have every goroutine accumulating across all p into the same output, a write
// conflict. We therefore keep the i loop outermost, so callers can split it
// safely, and accept a strided read of A: for fixed i, A[p,i] walks a column
// with stride m. A is the smaller operand, so paying the stride there is right.
//
// Four rows at a time earns a bonus in this case: because A is stored [k,m], the
// four values A[p, i..i+3] the block needs are adjacent, so the blocking also
// turns four strided loads into one contiguous read.
//
// Note m is needed here (unlike kernelNN) precisely because it is A's row
// stride under transposition.
func kernelTN(lo, hi, m, n, k int, a, b, c []float32, accum bool) {
	if !accum {
		cc := c[lo*n : hi*n]
		for i := range cc {
			cc[i] = 0
		}
	}
	i := lo
	for ; i+4 <= hi; i += 4 {
		c0 := c[i*n : i*n+n]
		c1 := c[(i+1)*n : (i+1)*n+n]
		c2 := c[(i+2)*n : (i+2)*n+n]
		c3 := c[(i+3)*n : (i+3)*n+n]
		for p := 0; p < k; p++ {
			av := a[p*m+i : p*m+i+4]
			v0, v1, v2, v3 := av[0], av[1], av[2], av[3]
			brow := b[p*n : p*n+n]
			for j, bv := range brow {
				c0[j] += v0 * bv
				c1[j] += v1 * bv
				c2[j] += v2 * bv
				c3[j] += v3 * bv
			}
		}
	}
	for ; i < hi; i++ {
		crow := c[i*n : i*n+n]
		for p := 0; p < k; p++ {
			av := a[p*m+i]
			brow := b[p*n : p*n+n]
			for j, bv := range brow {
				crow[j] += av * bv
			}
		}
	}
}

// kernelTT computes rows [lo,hi) of C[m,n] = A[k,m]ᵀ @ B[n,k]ᵀ.
//
// Both operands are read against the grain and no loop order fixes both, so this
// is several times slower than the others. It exists so the Backend contract is
// total rather than having a hole that panics, and it does get used: it is the
// dA gradient of the doubly-transposed matmul. If it ever dominates a profile
// the fix is to transpose an operand explicitly, but the better question would
// be why the shapes ended up this way.
func kernelTT(lo, hi, m, n, k int, a, b, c []float32, accum bool) {
	for i := lo; i < hi; i++ {
		crow := c[i*n : i*n+n]
		for j := 0; j < n; j++ {
			brow := b[j*k : j*k+k]
			var sum float32
			for p := 0; p < k; p++ {
				sum += a[p*m+i] * brow[p]
			}
			if accum {
				crow[j] += sum
			} else {
				crow[j] = sum
			}
		}
	}
}

// matMul2D dispatches to the right kernel, parallelising over output rows.
func matMul2D(m, n, k int, a, b, c []float32, flags MatMulFlags) {
	accum := flags&Accumulate != 0
	switch flags & (TransA | TransB) {
	case 0:
		ParallelChunk(m, rowsPerWorker, func(lo, hi int) { kernelNN(lo, hi, n, k, a, b, c, accum) })
	case TransB:
		ParallelChunk(m, rowsPerWorker, func(lo, hi int) { kernelNT(lo, hi, n, k, a, b, c, accum) })
	case TransA:
		ParallelChunk(m, rowsPerWorker, func(lo, hi int) { kernelTN(lo, hi, m, n, k, a, b, c, accum) })
	default:
		ParallelChunk(m, rowsPerWorker, func(lo, hi int) { kernelTT(lo, hi, m, n, k, a, b, c, accum) })
	}
}

// matMulSerial runs the whole [0,m) range on the calling goroutine. Batched
// matmul uses this, having already parallelised over the batch.
func matMulSerial(m, n, k int, a, b, c []float32, flags MatMulFlags) {
	accum := flags&Accumulate != 0
	switch flags & (TransA | TransB) {
	case 0:
		kernelNN(0, m, n, k, a, b, c, accum)
	case TransB:
		kernelNT(0, m, n, k, a, b, c, accum)
	case TransA:
		kernelTN(0, m, m, n, k, a, b, c, accum)
	default:
		kernelTT(0, m, m, n, k, a, b, c, accum)
	}
}
