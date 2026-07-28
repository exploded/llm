package web

import (
	"fmt"
	"math"
	"strings"

	"github.com/exploded/llm/internal/train"
)

// renderCurve draws the loss curve as inline SVG, server-side.
//
// No charting library, consistent with the project's zero-dependency rule — and
// for a line plot that turns out not to be a sacrifice. The whole thing is a
// polyline and some axis labels; the parts that usually justify a library
// (interaction, layout, legends) are not needed here.
//
// The y axis is logarithmic. Loss falls fast early and then crawls, so on a linear
// axis the interesting part of training — the long tail where the model is
// actually learning language rather than letter frequencies — is compressed into a
// flat line at the bottom. A log axis gives equal visual weight to each halving,
// which is the right way to look at a loss curve.
func renderCurve(history []train.Progress) string {
	const (
		width  = 760
		height = 260
		padL   = 52
		padR   = 16
		padT   = 14
		padB   = 30
	)
	if len(history) < 2 {
		return fmt.Sprintf(`<svg viewBox="0 0 %d %d" class="curve"><text x="%d" y="%d" class="axis">waiting for the first steps…</text></svg>`,
			width, height, width/2-90, height/2)
	}

	plotW := float64(width - padL - padR)
	plotH := float64(height - padT - padB)

	minLoss, maxLoss := math.Inf(1), math.Inf(-1)
	maxStep := 0
	for _, p := range history {
		for _, v := range []float64{p.TrainLoss, p.ValLoss} {
			if v > 0 && !math.IsNaN(v) && !math.IsInf(v, 0) {
				minLoss = math.Min(minLoss, v)
				maxLoss = math.Max(maxLoss, v)
			}
		}
		if p.Step > maxStep {
			maxStep = p.Step
		}
	}
	if math.IsInf(minLoss, 1) || minLoss <= 0 {
		minLoss = 0.01
	}
	if maxLoss <= minLoss {
		maxLoss = minLoss * 2
	}
	// A little headroom so the curve does not touch the frame.
	logMin := math.Log(minLoss) - 0.05
	logMax := math.Log(maxLoss) + 0.05

	x := func(step int) float64 {
		if maxStep == 0 {
			return padL
		}
		return padL + plotW*float64(step)/float64(maxStep)
	}
	y := func(loss float64) float64 {
		t := (math.Log(loss) - logMin) / (logMax - logMin)
		return float64(padT) + plotH*(1-t)
	}

	var b strings.Builder
	fmt.Fprintf(&b, `<svg viewBox="0 0 %d %d" class="curve" preserveAspectRatio="xMidYMid meet">`, width, height)

	// Horizontal gridlines at round loss values within range.
	for _, level := range niceLevels(minLoss, maxLoss) {
		yy := y(level)
		fmt.Fprintf(&b, `<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" class="grid"/>`,
			padL, yy, width-padR, yy)
		fmt.Fprintf(&b, `<text x="%d" y="%.1f" class="axis" text-anchor="end">%s</text>`,
			padL-6, yy+4, trimFloat(level))
	}

	// Training loss.
	var pts strings.Builder
	for _, p := range history {
		if p.TrainLoss <= 0 || math.IsNaN(p.TrainLoss) {
			continue
		}
		fmt.Fprintf(&pts, "%.1f,%.1f ", x(p.Step), y(p.TrainLoss))
	}
	fmt.Fprintf(&b, `<polyline points="%s" class="line-train"/>`, strings.TrimSpace(pts.String()))

	// Validation loss, drawn only at evaluation points.
	var valPts strings.Builder
	valCount := 0
	for _, p := range history {
		if !p.HasEval || p.ValLoss <= 0 {
			continue
		}
		fmt.Fprintf(&valPts, "%.1f,%.1f ", x(p.Step), y(p.ValLoss))
		valCount++
	}
	if valCount >= 2 {
		fmt.Fprintf(&b, `<polyline points="%s" class="line-val"/>`, strings.TrimSpace(valPts.String()))
	}
	for _, p := range history {
		if p.HasEval && p.ValLoss > 0 {
			fmt.Fprintf(&b, `<circle cx="%.1f" cy="%.1f" r="2.5" class="dot-val"/>`, x(p.Step), y(p.ValLoss))
		}
	}

	// Axes and legend.
	fmt.Fprintf(&b, `<line x1="%d" y1="%d" x2="%d" y2="%d" class="axis-line"/>`,
		padL, height-padB, width-padR, height-padB)
	fmt.Fprintf(&b, `<text x="%d" y="%d" class="axis">0</text>`, padL, height-8)
	fmt.Fprintf(&b, `<text x="%d" y="%d" class="axis" text-anchor="end">step %d</text>`,
		width-padR, height-8, maxStep)
	fmt.Fprintf(&b, `<text x="%d" y="%d" class="axis">loss (log scale)</text>`, padL, padT-2)

	fmt.Fprintf(&b, `<g transform="translate(%d,%d)">`, width-padR-150, padT+6)
	b.WriteString(`<line x1="0" y1="0" x2="18" y2="0" class="line-train"/><text x="24" y="4" class="axis">train</text>`)
	b.WriteString(`<line x1="70" y1="0" x2="88" y2="0" class="line-val"/><text x="94" y="4" class="axis">val</text>`)
	b.WriteString(`</g>`)

	b.WriteString(`</svg>`)
	return b.String()
}

// niceLevels returns round gridline values spanning the range.
func niceLevels(min, max float64) []float64 {
	var out []float64
	candidates := []float64{0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5,
		0.75, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 15, 20}
	for _, c := range candidates {
		if c >= min*0.95 && c <= max*1.05 {
			out = append(out, c)
		}
	}
	if len(out) == 0 {
		out = []float64{min, max}
	}
	// Too many gridlines is noise; thin them.
	for len(out) > 8 {
		thinned := out[:0]
		for i, v := range out {
			if i%2 == 0 {
				thinned = append(thinned, v)
			}
		}
		out = thinned
	}
	return out
}

func trimFloat(f float64) string {
	s := fmt.Sprintf("%.3f", f)
	s = strings.TrimRight(s, "0")
	s = strings.TrimRight(s, ".")
	if s == "" {
		s = "0"
	}
	return s
}
