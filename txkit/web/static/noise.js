// Count noise explorer: an interactive teaching page (runs entirely in the browser, also on the static site).
// Shows why RNA-seq counts need a negative-binomial model: Poisson counting noise + biological dispersion, and how
// replicates and dispersion set the power to detect a fold change.
import { $, app, esc, rng, route, slider } from './core.js';
import { plotSvg } from './plot.js';
import { meanVar, nb, poisson, power } from './nbsim.js';

const S = { mu: 50, alpha: 0.1, n: 3, lfc: 1 };

function histogram(xs, bins) {
  const h = new Array(bins.length - 1).fill(0);
  for (const x of xs) {
    const i = bins.findIndex((b, k) => k < bins.length - 1 && x >= b && x < bins[k + 1]);
    if (i >= 0) h[i]++;
  }
  return h.map(v => v / xs.length);
}

function draw() {
  const r = rng(11);
  const pois = Array.from({ length: 3000 }, () => poisson(r, S.mu));
  const nbx = Array.from({ length: 3000 }, () => nb(r, S.mu, S.alpha));
  const hi = Math.max(...nbx, ...pois) + 1, step = Math.max(1, Math.ceil(hi / 40));
  const bins = Array.from({ length: Math.ceil(hi / step) + 1 }, (_, i) => i * step);
  const mid = bins.slice(0, -1).map(b => b + step / 2);
  const [, vp] = meanVar(pois), [, vn] = meanVar(nbx);
  $('#n-hist').innerHTML = plotSvg({ title: 'counts', xlabel: 'count in one sample', ylabel: 'fraction of samples', series: [
    { name: `Poisson (technical noise only), SD ${Math.sqrt(vp).toFixed(1)}`, x: mid, y: histogram(pois, bins), kind: 'line' },
    { name: `Negative binomial (+ biological variation), SD ${Math.sqrt(vn).toFixed(1)}`, x: mid, y: histogram(nbx, bins), kind: 'line' }] });
  const mus = Array.from({ length: 40 }, (_, i) => 10 ** (i / 10));
  $('#n-mv').innerHTML = plotSvg({ title: 'mean-variance', xlabel: 'mean count', ylabel: 'variance', logx: true, logy: true, series: [
    { name: 'Poisson: Var = mu', x: mus, y: mus, kind: 'line', dash: true },
    { name: `NB: Var = mu + ${S.alpha} mu^2`, x: mus, y: mus.map(m => m + S.alpha * m * m), kind: 'line' },
    { name: 'current mean', x: [S.mu], y: [S.mu + S.alpha * S.mu * S.mu], kind: 'scatter' }] });
  const ns = [2, 3, 4, 5, 6, 8, 10, 12];
  const pw = ns.map(n => power(r, { mu: S.mu, alpha: S.alpha, n, lfc: S.lfc, sims: 300 }));
  const fp = ns.map(n => power(r, { mu: S.mu, alpha: S.alpha, n, lfc: 0, sims: 300 }));
  $('#n-pow').innerHTML = plotSvg({ title: 'power', xlabel: 'replicates per group', ylabel: 'fraction of experiments with p < 0.05', series: [
    { name: `power to detect log2FC ${S.lfc}`, x: ns, y: pw, kind: 'line' },
    { name: 'false-positive rate (no change)', x: ns, y: fp, kind: 'line', dash: true }] });
  const cv = Math.sqrt(S.alpha) * 100;
  $('#n-say').innerHTML = `At mean ${S.mu} the Poisson SD is ${Math.sqrt(S.mu).toFixed(1)}; dispersion ${S.alpha} adds a
    biological coefficient of variation of ${cv.toFixed(0)} %, so the total SD is ${Math.sqrt(S.mu + S.alpha * S.mu * S.mu).toFixed(1)}.
    With ${S.n} replicates per group the power to detect a ${(2 ** S.lfc).toFixed(1)}-fold change is
    <b>${(pw[ns.indexOf(S.n)] ?? power(r, { ...S, sims: 300 })).toFixed(2)}</b>.
    ${S.alpha * S.mu > 1 ? 'Biological variation dominates here: more replicates help, deeper sequencing barely does.'
      : 'Counting noise dominates here (low counts): deeper sequencing would help.'}`;
}

route('noise', () => {
  app().innerHTML = `<p class="kicker">Interactive · runs in your browser</p><h1>Count noise explorer</h1>
    <p class="lead">Why RNA-seq counts are modelled as negative binomial, and why replicates matter more than depth once a
      gene is well covered. Move the sliders.</p>
    <div class="side"><div class="panel" id="n-ctl"><h3>Settings</h3></div>
      <div><div class="callout a" id="n-say"></div>
        <p class="small mute">Variance = mu + alpha mu^2. The first term is counting (shot) noise, the second is how much the true
          expression varies between biological replicates: sqrt(alpha) is that coefficient of variation. DESeq2 and edgeR
          estimate alpha per gene and shrink it toward a trend (see <a href="#/tool/de_nb">differential expression</a>).</p></div></div>
    <div class="ngrid"><figure><h3>Same mean, two noise models</h3><div id="n-hist"></div></figure>
      <figure><h3>Mean-variance relationship</h3><div id="n-mv"></div></figure>
      <figure class="span"><h3>Power and false positives vs replicates</h3><div id="n-pow"></div>
        <figcaption>${esc('Simulated two-group experiments, Wald test on log means with the dispersion known (a best case).')}</figcaption></figure></div>`;
  const host = $('#n-ctl');
  let timer = 0;
  const later = () => { clearTimeout(timer); timer = setTimeout(draw, 60); };
  const mus = [2, 5, 10, 20, 50, 100, 200, 500, 1000, 5000];
  slider(host, { id: 'mu', label: 'Mean count', min: 0, max: mus.length - 1, value: mus.indexOf(S.mu), fmt: i => mus[i] },
    v => { S.mu = mus[v]; later(); });
  slider(host, { id: 'alpha', label: 'Dispersion alpha', min: 0, max: 1, step: 0.01, value: S.alpha }, v => { S.alpha = v; later(); });
  slider(host, { id: 'n', label: 'Replicates per group', min: 2, max: 12, value: S.n }, v => { S.n = v; later(); });
  slider(host, { id: 'lfc', label: 'True log2 fold change', min: 0.25, max: 3, step: 0.25, value: S.lfc }, v => { S.lfc = v; later(); });
  draw();
});
