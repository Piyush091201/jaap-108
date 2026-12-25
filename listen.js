/* Counts repetitions of a phrase in one person's voice, entirely on the device.
   1. FrontEnd turns audio into 50 "voice fingerprints" (MFCC features) per second.
   2. learnVoice() builds a voiceprint from a few chants the person marked by tapping.
   3. Matcher slides that voiceprint along live audio (subsequence dynamic time warping),
      so it copes with faster or slower chanting, with or without pauses. */
(function (root) {
  const DIM = 12, MELS = 26, HOP_S = 0.02, WINDOW_S = 0.032, HISTORY = 500;

  function fft(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { const t = re[i]; re[i] = re[j]; re[j] = t; }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const angle = -2 * Math.PI / len, half = len >> 1;
      for (let k = 0; k < half; k++) {
        const c = Math.cos(angle * k), s = Math.sin(angle * k);
        for (let i = k; i < n; i += len) {
          const j = i + half;
          const xr = re[j] * c - im[j] * s, xi = re[j] * s + im[j] * c;
          re[j] = re[i] - xr; im[j] = im[i] - xi;
          re[i] += xr; im[i] += xi;
        }
      }
    }
  }

  class FrontEnd {
    constructor(sampleRate, onFrame) {
      this.onFrame = onFrame;
      this.hop = Math.round(sampleRate * HOP_S);
      this.size = Math.round(sampleRate * WINDOW_S);
      this.n = 1; while (this.n < this.size) this.n <<= 1;
      this.window = Float32Array.from({ length: this.size },
        (_, i) => 0.54 - 0.46 * Math.cos(2 * Math.PI * i / (this.size - 1)));
      this.buffer = new Float32Array(this.size);
      this.pending = this.size;
      this.levels = [];
      const mel = f => 1127 * Math.log(1 + f / 700), hz = m => 700 * (Math.exp(m / 1127) - 1);
      const lo = mel(120), hi = mel(6000);
      const edge = Array.from({ length: MELS + 2 },
        (_, i) => hz(lo + (hi - lo) * i / (MELS + 1)) * this.n / sampleRate);
      this.filters = Array.from({ length: MELS }, (_, m) => {
        const [a, b, c] = [edge[m], edge[m + 1], edge[m + 2]], out = [];
        for (let k = Math.ceil(a); k <= c; k++) {
          const w = k <= b ? (k - a) / (b - a) : (c - k) / (c - b);
          if (w > 0) out.push([k, w]);
        }
        return out;
      });
    }
    push(samples) {
      for (let offset = 0; offset < samples.length;) {
        const take = Math.min(this.pending, samples.length - offset);
        this.buffer.copyWithin(0, take);
        this.buffer.set(samples.subarray(offset, offset + take), this.size - take);
        offset += take;
        this.pending -= take;
        if (this.pending === 0) { this.pending = this.hop; this.frame(); }
      }
    }
    frame() {
      let energy = 1e-10;
      for (const v of this.buffer) energy += v * v / this.size;
      const db = 10 * Math.log10(energy);
      this.levels.push(db);
      if (this.levels.length > HISTORY) this.levels.shift();
      let floor = Infinity, peak = -Infinity;
      for (const v of this.levels) { if (v < floor) floor = v; if (v > peak) peak = v; }
      // Voice must stand clear of the quietest moment in the last ten seconds.
      floor = Math.max(floor, -75);
      const voiced = db > floor + Math.min(14, Math.max(8, (peak - floor) * 0.35));
      if (!voiced) return this.onFrame(null);

      const re = new Float32Array(this.n), im = new Float32Array(this.n);
      for (let i = 0; i < this.size; i++) {
        re[i] = (this.buffer[i] - (i ? 0.95 * this.buffer[i - 1] : 0)) * this.window[i];
      }
      fft(re, im);
      const logs = this.filters.map(filter => {
        let sum = 1e-9;
        for (const [k, w] of filter) sum += w * (re[k] * re[k] + im[k] * im[k]);
        return Math.log(sum);
      });
      const out = new Float32Array(DIM);
      for (let c = 0; c < DIM; c++) {
        for (let m = 0; m < MELS; m++) out[c] += logs[m] * Math.cos(Math.PI * (c + 1) * (m + 0.5) / MELS);
      }
      this.onFrame(out);
    }
  }

  const normalise = (frame, mean, std) => frame.map((v, i) => (v - mean[i]) / std[i]);

  class Matcher {
    constructor(template, threshold) {
      this.template = template;
      this.threshold = threshold;
      const J = template.length;
      this.cost = new Float32Array(J + 1).fill(Infinity);
      this.start = new Int32Array(J + 1);
      this.t = 0;
      this.found = null;
    }
    score(j) { return this.cost[j] / (this.t - this.start[j] + 1 + j); }
    fits(j) {
      const ratio = (this.t - this.start[j] + 1) / j;
      return ratio > 0.55 && ratio < 1.9;
    }
    // Feed one voiced frame; returns true when a repetition has just been completed.
    step(frame) {
      const { template, cost, start } = this, J = template.length;
      this.t++;
      let diagCost = 0, diagStart = this.t;
      cost[0] = 0; start[0] = this.t;
      for (let j = 1; j <= J; j++) {
        const ref = template[j - 1];
        let d = 0;
        for (let i = 0; i < DIM; i++) { const e = frame[i] - ref[i]; d += e * e; }
        d = Math.sqrt(d / DIM);
        const upCost = cost[j], upStart = start[j];
        let best = diagCost + 2 * d, from = diagStart;
        if (upCost + d < best) { best = upCost + d; from = upStart; }
        if (j > 1 && cost[j - 1] + d < best) { best = cost[j - 1] + d; from = start[j - 1]; }
        cost[j] = best; start[j] = from;
        diagCost = upCost; diagStart = upStart;
      }
      const s = this.score(J);
      if (s <= this.threshold && this.fits(J) && (!this.found || s < this.found.score)) {
        this.found = { score: s, end: this.t };
      }
      return !!this.found && this.t - this.found.end >= 12 && this.accept();
    }
    // Call when the voice pauses: accepts a match at once, even if the last sound trailed off.
    pause() {
      if (this.found) return this.accept();
      const J = this.template.length;
      for (let j = J; j >= Math.ceil(J * 0.88); j--) {
        if (this.t && this.score(j) <= this.threshold && this.fits(j)) {
          this.found = { score: this.score(j), end: this.t };
          return this.accept();
        }
      }
      return false;
    }
    accept() {
      // Drop paths that belong to the counted chant so that it can never count twice.
      const limit = this.found.end - this.template.length * 0.25;
      for (let j = 1; j < this.cost.length; j++) if (this.start[j] < limit) this.cost[j] = Infinity;
      this.found = null;
      return true;
    }
  }

  function bestScore(template, frames, anyLength) {
    const m = new Matcher(template, -1);
    let best = Infinity;
    for (const f of frames) {
      m.step(f);
      if (anyLength || m.fits(template.length)) best = Math.min(best, m.score(template.length));
    }
    return best;
  }

  /* frames: everything heard while teaching (null = silence); marks: frame index of each tap. */
  function learnVoice(frames, marks) {
    const cuts = marks.map(mark => {
      // Prefer the pause nearest the tap; otherwise allow for reaction time.
      let best = null;
      for (let i = Math.max(0, mark - 60); i < Math.min(frames.length, mark + 25);) {
        if (frames[i]) { i++; continue; }
        let end = i;
        while (end < frames.length && !frames[end]) end++;
        const gap = i > mark ? i - mark : end < mark ? mark - end : 0;
        if (end - i >= 8 && (!best || gap < best.gap)) best = { gap, at: i };
        i = end;
      }
      return best ? best.at : Math.max(0, mark - 8);
    });
    const raw = cuts.map((cut, i) => frames.slice(i ? cuts[i - 1] : 0, cut).filter(Boolean));
    const all = raw.flat();
    if (raw.some(s => s.length < 30)) return null;
    const mean = new Array(DIM).fill(0), std = new Array(DIM).fill(0);
    for (const f of all) f.forEach((v, i) => { mean[i] += v / all.length; });
    for (const f of all) f.forEach((v, i) => { std[i] += (v - mean[i]) ** 2 / all.length; });
    std.forEach((v, i) => { std[i] = Math.sqrt(v) || 1; });
    const segments = raw.map(s => s.map(f => normalise(f, mean, std)));

    let pick = null;
    segments.forEach((template, i) => {
      const others = segments.filter((_, k) => k !== i);
      const same = others.map(s => bestScore(template, s)).sort((a, b) => a - b);
      // One badly timed tap should not spoil the lesson, so the worst score is ignored.
      const match = same[Math.max(0, same.length - 2)];
      // The same voice played backwards stands in for "other speech".
      const other = bestScore(template, others.flat().reverse(), true);
      if (!pick || other - match > pick.other - pick.match || !Number.isFinite(pick.match)) pick = { template, match, other };
    });
    if (!Number.isFinite(pick.match) || !(pick.other > pick.match * 1.15)) return null;
    const round = v => Math.round(v * 1000) / 1000;
    return {
      mean, std,
      threshold: pick.match + (pick.other - pick.match) * 0.5,
      template: pick.template.map(f => Array.from(f, round)),
    };
  }

  class Counter {
    constructor(voice, onMatch) {
      this.std = voice.std;
      this.mean = voice.mean.slice();
      this.matcher = new Matcher(voice.template, voice.threshold);
      this.onMatch = onMatch;
      this.quiet = 0;
    }
    push(frame) {
      if (!frame) {
        if (++this.quiet === 20 && this.matcher.pause()) this.onMatch();
        return;
      }
      this.quiet = 0;
      // Follow slow changes such as the phone being moved.
      frame.forEach((v, i) => { this.mean[i] += (v - this.mean[i]) / 1500; });
      if (this.matcher.step(normalise(frame, this.mean, this.std))) this.onMatch();
    }
  }

  const api = { FrontEnd, Counter, learnVoice };
  if (typeof module !== 'undefined') module.exports = api; else root.Listen = api;
})(this);
