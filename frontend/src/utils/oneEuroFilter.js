// Low-latency smoothing filter used for per-frame joint angle metrics.
export class OneEuroFilter {
  constructor(freq, minCutoff = 1.0, beta = 0.0, dCutoff = 1.0) {
    this.freq = freq;
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.x = null;
    this.dx = 0;
    this.lastTime = null;
  }

  alpha(cutoff) {
    const te = 1.0 / this.freq;
    const tau = 1.0 / (2 * Math.PI * cutoff);
    return 1.0 / (1.0 + tau / te);
  }

  filter(value) {
    if (this.x === null) {
      this.x = value;
      return value;
    }

    const dx = (value - this.x) * this.freq;
    const edx = this.dx + this.alpha(this.dCutoff) * (dx - this.dx);
    this.dx = edx;

    const cutoff = this.minCutoff + this.beta * Math.abs(edx);
    const result = this.x + this.alpha(cutoff) * (value - this.x);
    this.x = result;
    return result;
  }
}

export default OneEuroFilter;
