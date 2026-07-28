package tensor

import (
	"math"
	"sync"
)

// Normalisation and activation kernels, plus their backward passes.
//
// These are row-wise: they treat the tensor as [Rows, Cols] and normalise over
// the last dimension. The backward passes are the mathematically fiddly part of
// the whole project, so each derivation is written out above its implementation.
// Every one of them is verified against finite differences in the tests — the
// algebra below is easy to get subtly wrong, and a subtly wrong gradient does not
// crash, it just makes the model learn worse.

// SoftmaxBackward accumulates the gradient of a row-wise softmax into dx, given
// the softmax *output* y and the incoming gradient dy.
//
// The derivation. For one row, y_i = exp(x_i)/sum_k exp(x_k). The Jacobian is
//
//	dy_i/dx_j = y_i (δ_ij - y_j)
//
// so the vector-Jacobian product is
//
//	dx_j = sum_i dy_i y_i (δ_ij - y_j) = y_j (dy_j - sum_i dy_i y_i)
//
// The key point is that the whole Jacobian never needs to be materialised: the
// sum term is a single scalar per row. A naive implementation that built the
// C×C Jacobian would need V² memory for the output softmax, which for a
// vocabulary of 4096 is 16M floats per row.
//
// Note this takes the softmax output y, not its input. That is why the forward
// activations must be kept alive for the backward pass.
func SoftmaxBackward(dx, y, dy *Tensor) {
	cols := y.Cols()
	ParallelChunk(y.Rows(), 16, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			yr := y.Data[i*cols : (i+1)*cols]
			dyr := dy.Data[i*cols : (i+1)*cols]
			dxr := dx.Data[i*cols : (i+1)*cols]
			var dot float64
			for j, yv := range yr {
				dot += float64(dyr[j]) * float64(yv)
			}
			d := float32(dot)
			for j, yv := range yr {
				dxr[j] += yv * (dyr[j] - d)
			}
		}
	})
}

// RMSNorm writes into dst the RMS-normalised rows of src, scaled elementwise by
// weight: dst = src / rms(src) * weight, where rms(x) = sqrt(mean(x²) + eps).
//
// RMSNorm rather than LayerNorm is the modern default for transformers because
// it drops the mean subtraction and the bias, costing one pass over the row
// instead of two and losing nothing measurable in quality. We implement both so
// the difference can be measured rather than assumed.
//
// invRMS, if non-nil, receives one value per row, saved for the backward pass so
// it need not be recomputed.
func RMSNorm(dst, src, weight *Tensor, eps float32, invRMS []float32) {
	cols := src.Cols()
	if weight.Len() != cols {
		panic("tensor: RMSNorm weight length must equal the last dimension")
	}
	g := weight.Data
	ParallelChunk(src.Rows(), 16, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			row := src.Data[i*cols : (i+1)*cols]
			out := dst.Data[i*cols : (i+1)*cols]
			// float64 accumulation: for a 1024-wide row of values around 1, a
			// float32 sum of squares loses enough precision to shift the
			// normalisation constant visibly.
			var ss float64
			for _, v := range row {
				ss += float64(v) * float64(v)
			}
			inv := float32(1 / math.Sqrt(ss/float64(cols)+float64(eps)))
			if invRMS != nil {
				invRMS[i] = inv
			}
			for j, v := range row {
				out[j] = v * inv * g[j]
			}
		}
	})
}

// RMSNormBackward accumulates gradients into dx and dWeight.
//
// The derivation. With r = rms(x), xhat = x/r and y_j = xhat_j * g_j:
//
//	dL/dg_j = sum over rows of dy_j * xhat_j
//
// For the input, note that r depends on every x_i, so each output depends on
// every input:
//
//	dr/dx_i   = x_i / (C·r)
//	dy_j/dx_i = g_j (δ_ij / r − x_j x_i / (C r³))
//
// Contracting with dy gives, per row,
//
//	dL/dx_i = (dy_i g_i)/r − x_i·s/(C r³)   where s = Σ_j dy_j g_j x_j
//
// The second term is what makes normalisation layers subtle: it couples every
// element of the row. An implementation that forgot it would still produce
// plausible-looking gradients that point in roughly the right direction, and the
// model would train, just worse. Only a gradient check catches that.
func RMSNormBackward(dx, dWeight, x, weight, dy *Tensor, invRMS []float32) {
	cols := x.Cols()
	rows := x.Rows()
	g := weight.Data
	c := float32(cols)

	// dWeight sums over every row, so parallel workers would all accumulate into
	// the same C-wide buffer. Rather than lock, each worker keeps a private
	// accumulator and they are merged at the end.
	partials := make([][]float32, 0, Workers)
	var mu sync.Mutex
	ParallelChunk(rows, 16, func(lo, hi int) {
		local := make([]float32, cols)
		for i := lo; i < hi; i++ {
			xr := x.Data[i*cols : (i+1)*cols]
			dyr := dy.Data[i*cols : (i+1)*cols]
			dxr := dx.Data[i*cols : (i+1)*cols]
			inv := invRMS[i]

			var s float64
			for j, xv := range xr {
				dg := dyr[j] * g[j]
				s += float64(dg) * float64(xv)
				local[j] += dyr[j] * xv * inv
			}
			// x_i·s/(C·r³) rewritten with inv = 1/r as x_i·s·inv³/C.
			coef := float32(s) * inv * inv * inv / c
			for j, xv := range xr {
				dxr[j] += dyr[j]*g[j]*inv - xv*coef
			}
		}
		mu.Lock()
		partials = append(partials, local)
		mu.Unlock()
	})
	dw := dWeight.Data
	for _, p := range partials {
		for j, v := range p {
			dw[j] += v
		}
	}
}

// LayerNorm writes into dst the mean-and-variance normalised rows of src, scaled
// by weight and shifted by bias. bias may be nil.
//
// mean and invStd, if non-nil, receive one value per row for the backward pass.
func LayerNorm(dst, src, weight, bias *Tensor, eps float32, mean, invStd []float32) {
	cols := src.Cols()
	if weight.Len() != cols {
		panic("tensor: LayerNorm weight length must equal the last dimension")
	}
	if bias != nil && bias.Len() != cols {
		panic("tensor: LayerNorm bias length must equal the last dimension")
	}
	g := weight.Data
	ParallelChunk(src.Rows(), 16, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			row := src.Data[i*cols : (i+1)*cols]
			out := dst.Data[i*cols : (i+1)*cols]

			var sum float64
			for _, v := range row {
				sum += float64(v)
			}
			m := sum / float64(cols)

			// Variance via the sum of squared deviations, not via
			// E[x²] − E[x]². The latter is one pass and algebraically identical,
			// but it subtracts two large nearly-equal numbers and loses
			// catastrophic precision when the mean is large relative to the
			// spread — it can even go negative and produce NaN from the sqrt.
			var ss float64
			for _, v := range row {
				d := float64(v) - m
				ss += d * d
			}
			variance := ss / float64(cols)
			inv := float32(1 / math.Sqrt(variance+float64(eps)))

			mf := float32(m)
			if mean != nil {
				mean[i] = mf
			}
			if invStd != nil {
				invStd[i] = inv
			}
			for j, v := range row {
				xhat := (v - mf) * inv
				out[j] = xhat*g[j] + biasAt(bias, j)
			}
		}
	})
}

func biasAt(b *Tensor, j int) float32 {
	if b == nil {
		return 0
	}
	return b.Data[j]
}

// LayerNormBackward accumulates gradients into dx, dWeight and dBias (dBias may
// be nil).
//
// The derivation. With xhat = (x−μ)/σ and y = xhat·g + b:
//
//	dL/db_j = Σ dy_j
//	dL/dg_j = Σ dy_j·xhat_j
//
// and for the input, writing dxhat_i = dy_i·g_i,
//
//	dL/dx_i = (1/σ)·( dxhat_i − mean(dxhat) − xhat_i·mean(dxhat·xhat) )
//
// The two mean terms are the corrections for the fact that μ and σ themselves
// depend on every element of the row. They are what a from-scratch
// implementation typically gets wrong.
func LayerNormBackward(dx, dWeight, dBias, x, weight, dy *Tensor, mean, invStd []float32) {
	cols := x.Cols()
	rows := x.Rows()
	g := weight.Data
	cf := float32(cols)

	type partial struct{ dw, db []float32 }
	partials := make([]partial, 0, Workers)
	var mu sync.Mutex

	ParallelChunk(rows, 16, func(lo, hi int) {
		locDW := make([]float32, cols)
		var locDB []float32
		if dBias != nil {
			locDB = make([]float32, cols)
		}
		for i := lo; i < hi; i++ {
			xr := x.Data[i*cols : (i+1)*cols]
			dyr := dy.Data[i*cols : (i+1)*cols]
			dxr := dx.Data[i*cols : (i+1)*cols]
			m, inv := mean[i], invStd[i]

			var sumDxhat, sumDxhatXhat float64
			for j, xv := range xr {
				xhat := (xv - m) * inv
				dxhat := dyr[j] * g[j]
				sumDxhat += float64(dxhat)
				sumDxhatXhat += float64(dxhat) * float64(xhat)
				locDW[j] += dyr[j] * xhat
				if locDB != nil {
					locDB[j] += dyr[j]
				}
			}
			meanDxhat := float32(sumDxhat) / cf
			meanDxhatXhat := float32(sumDxhatXhat) / cf
			for j, xv := range xr {
				xhat := (xv - m) * inv
				dxhat := dyr[j] * g[j]
				dxr[j] += inv * (dxhat - meanDxhat - xhat*meanDxhatXhat)
			}
		}
		mu.Lock()
		partials = append(partials, partial{locDW, locDB})
		mu.Unlock()
	})

	dw := dWeight.Data
	for _, p := range partials {
		for j, v := range p.dw {
			dw[j] += v
		}
		if dBias != nil {
			db := dBias.Data
			for j, v := range p.db {
				db[j] += v
			}
		}
	}
}

// SiLU writes the SiLU (also called swish) activation of src into dst:
// silu(x) = x·sigmoid(x).
//
// Included alongside GELU because they are near-identical in effect and the
// difference in cost is measurable — SiLU needs one exp, GELU needs a tanh plus
// a cubic. Which to use is exactly the sort of question this project should
// answer by experiment.
func SiLU(dst, src *Tensor) {
	dst.MustSameShape(src, "SiLU")
	s, d := src.Data, dst.Data
	Parallel(len(s), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			x := float64(s[i])
			d[i] = float32(x / (1 + math.Exp(-x)))
		}
	})
}

// SiLUBackward accumulates dSiLU/dx · dy into dx.
//
//	d/dx [x·σ(x)] = σ(x)·(1 + x·(1 − σ(x)))
func SiLUBackward(dx, x, dy *Tensor) {
	dx.MustSameShape(x, "SiLUBackward")
	gx, xs, gy := dx.Data, x.Data, dy.Data
	Parallel(len(gx), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			v := float64(xs[i])
			sig := 1 / (1 + math.Exp(-v))
			gx[i] += float32(sig*(1+v*(1-sig))) * gy[i]
		}
	})
}
