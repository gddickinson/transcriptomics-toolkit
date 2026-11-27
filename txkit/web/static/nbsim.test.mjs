// node nbsim.test.mjs: the negative-binomial sampler has the right mean and variance (run by tests/test_web.py).
import assert from 'node:assert/strict';
import { rng } from './core.js';
import { nb, meanVar, power } from './nbsim.js';
const r = rng(7);
for (const [mu, alpha] of [[5, 0], [20, 0.1], [200, 0.25]]) {
  const xs = Array.from({ length: 20000 }, () => nb(r, mu, alpha));
  const [m, v] = meanVar(xs), want = mu + alpha * mu * mu;
  assert.ok(Math.abs(m / mu - 1) < 0.03, `mean ${m} vs ${mu}`);
  assert.ok(Math.abs(v / want - 1) < 0.1, `var ${v} vs ${want}`);
}
const fp = power(r, { mu: 100, alpha: 0.1, n: 4, lfc: 0, sims: 2000 });
assert.ok(fp > 0.02 && fp < 0.09, `false-positive rate ${fp}`);
assert.ok(power(r, { mu: 100, alpha: 0.05, n: 5, lfc: 1.5, sims: 300 }) > 0.9);
console.log('nbsim ok');
