package tensor

// CPU is the reference Backend implementation, and the only one that exists
// today.
//
// It is called the reference implementation rather than the fallback for a
// reason: any future GPU backend will be validated by diffing its output
// against this one. A GPU kernel that is subtly wrong produces a model that
// trains slightly worse, which is close to undebuggable without a trusted
// result to compare against. So this code prioritises being obviously correct,
// and is optimised only where the optimisation does not obscure that.
type CPU struct{}

func (CPU) Name() string { return "cpu" }

// MatMul dispatches to the kernel specialised for the requested transposition,
// after validating shapes.
func (CPU) MatMul(a, b, c *Tensor, flags MatMulFlags) {
	m, n, k := matMulDims(a, b, c, flags)
	if m == 0 || n == 0 {
		return
	}
	// A zero-length reduction means the product is the empty sum, i.e. zero.
	// Without this the kernels would leave C untouched rather than zeroing it,
	// which would silently return stale values.
	if k == 0 {
		if flags&Accumulate == 0 {
			c.Zero()
		}
		return
	}
	matMul2D(m, n, k, a.Data, b.Data, c.Data, flags)
}

// The remaining methods delegate to the package-level kernels. Keeping the
// implementations as ordinary functions rather than burying them in methods means
// the tests can exercise them directly, and it keeps each kernel file readable on
// its own.

func (CPU) BatchMatMul(a, b, c *Tensor, flags MatMulFlags) { BatchMatMul(a, b, c, flags) }
func (CPU) AddRows(x, bias *Tensor)                        { AddRows(x, bias) }
func (CPU) Softmax(x *Tensor)                              { Softmax(x) }
func (CPU) SoftmaxBackward(dx, y, dy *Tensor)              { SoftmaxBackward(dx, y, dy) }
func (CPU) LogSoftmax(x *Tensor)                           { LogSoftmax(x) }
func (CPU) GELU(dst, src *Tensor)                          { GELU(dst, src) }
func (CPU) GELUBackward(dx, x, dy *Tensor)                 { GELUBackward(dx, x, dy) }
func (CPU) SiLU(dst, src *Tensor)                          { SiLU(dst, src) }
func (CPU) SiLUBackward(dx, x, dy *Tensor)                 { SiLUBackward(dx, x, dy) }
func (CPU) Embed(dst, table *Tensor, ids []int)            { Embed(dst, table, ids) }
func (CPU) EmbedBackward(dTable, dOut *Tensor, ids []int)  { EmbedBackward(dTable, dOut, ids) }
func (CPU) CausalMask(x *Tensor)                           { CausalMask(x) }
func (CPU) CausalMaskBackward(grad *Tensor)                { CausalMaskBackward(grad) }
func (CPU) SwapAxesInto(dst, x *Tensor, i, j int)          { SwapAxesInto(dst, x, i, j) }
func (CPU) Scale(x *Tensor, s float32)                     { Scale(x, s) }
func (CPU) Add(dst, src *Tensor)                           { Add(dst, src) }
func (CPU) Sum(x *Tensor) float64                          { return Sum(x) }
func (CPU) SumSquares(x *Tensor) float64                   { return SumSquares(x) }

func (CPU) RMSNorm(dst, src, weight *Tensor, eps float32, invRMS []float32) {
	RMSNorm(dst, src, weight, eps, invRMS)
}

func (CPU) RMSNormBackward(dx, dWeight, x, weight, dy *Tensor, invRMS []float32) {
	RMSNormBackward(dx, dWeight, x, weight, dy, invRMS)
}

func (CPU) LayerNorm(dst, src, weight, bias *Tensor, eps float32, mean, invStd []float32) {
	LayerNorm(dst, src, weight, bias, eps, mean, invStd)
}

func (CPU) LayerNormBackward(dx, dWeight, dBias, x, weight, dy *Tensor, mean, invStd []float32) {
	LayerNormBackward(dx, dWeight, dBias, x, weight, dy, mean, invStd)
}

func (CPU) AddPositional(x, table *Tensor, batch, seq int) {
	AddPositional(x, table, batch, seq)
}

func (CPU) AddPositionalBackward(dTable, dOut *Tensor, batch, seq int) {
	AddPositionalBackward(dTable, dOut, batch, seq)
}

// MatMul is a convenience wrapper around the default backend, so callers do not
// have to write tensor.Default.MatMul everywhere.
func MatMul(a, b, c *Tensor, flags MatMulFlags) { Default.MatMul(a, b, c, flags) }
