// Pure samplers and a tiny power simulation for the Count noise page (no DOM; tested by nbsim.test.mjs).
// Negative binomial = Poisson whose rate is gamma-distributed: Var = mu + alpha mu^2.

export function normal(r) {
  let u = 0, v = 0;
  while (u === 0) u = r();
  while (v === 0) v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// Gamma(shape k, scale 1) by Marsaglia & Tsang (2000); k < 1 via the boosting trick.
export function gamma(r, k) {
  if (k < 1) return gamma(r, k + 1) * Math.pow(r(), 1 / k);
  const d = k - 1 / 3, c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x, v;
    do { x = normal(r); v = 1 + c * x; } while (v <= 0);
    v = v * v * v;
    const u = r();
    if (u < 1 - 0.0331 * x ** 4 || Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

export function poisson(r, lam) {
  if (lam > 60) return Math.max(0, Math.round(lam + Math.sqrt(lam) * normal(r)));
  const L = Math.exp(-lam);
  let k = 0, p = 1;
  do { k++; p *= r(); } while (p > L);
  return k - 1;
}

export function nb(r, mu, alpha) {
  if (alpha <= 0) return poisson(r, mu);
  const k = 1 / alpha;
  return poisson(r, gamma(r, k) * mu / k);
}

export function meanVar(xs) {
  const m = xs.reduce((a, b) => a + b, 0) / xs.length;
  return [m, xs.reduce((a, b) => a + (b - m) ** 2, 0) / (xs.length - 1)];
}

// Fraction of simulated experiments (n replicates per group) where a Wald test on log means, with the dispersion
// known, gives p < 0.05: power when lfc != 0, false-positive rate when lfc = 0.
export function power(r, { mu, alpha, n, lfc, sims = 400 }) {
  const mu2 = mu * 2 ** lfc;
  let hits = 0;
  for (let s = 0; s < sims; s++) {
    let a = 0, b = 0;
    for (let i = 0; i < n; i++) { a += nb(r, mu, alpha); b += nb(r, mu2, alpha); }
    const m1 = (a + 0.5) / n, m2 = (b + 0.5) / n;
    const se = Math.sqrt((1 / m1 + alpha) / n + (1 / m2 + alpha) / n);
    if (Math.abs(Math.log(m2 / m1) / se) > 1.959964) hits++;
  }
  return hits / sims;
}
