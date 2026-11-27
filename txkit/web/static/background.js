// Faint field-themed background: a slowly breathing grid of spatial-transcriptomics "spots" whose colours drift
// between three expression domains. Cheap (redraws ~8 times a second) and off under prefers-reduced-motion.
export function background(canvas) {
  if (!canvas || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const g = canvas.getContext('2d');
  const fit = () => { canvas.width = innerWidth; canvas.height = innerHeight; };
  fit(); addEventListener('resize', fit);
  const css = getComputedStyle(document.documentElement);
  const cols = ['--accent', '--accent2', '--accent3'].map(v => css.getPropertyValue(v).trim() || '#3dffd2');
  const gap = 46;
  let last = 0;
  const tick = t => {
    requestAnimationFrame(tick);
    if (document.hidden || t - last < 120) return;
    last = t;
    g.clearRect(0, 0, canvas.width, canvas.height);
    const W = canvas.width, H = canvas.height, s = t * 0.00004;
    for (let y = gap / 2, row = 0; y < H; y += gap * 0.866, row++) {
      for (let x = (row % 2 ? gap : gap / 2); x < W; x += gap) {
        // three smooth "domains" from slowly moving waves; the strongest one colours the spot
        const a = Math.sin(x / 310 + s * 7) + Math.cos(y / 260 - s * 5);
        const b = Math.sin((x + y) / 420 - s * 6);
        const c = Math.cos((x - y) / 380 + s * 4);
        const k = a > b && a > c ? 0 : b > c ? 1 : 2;
        const level = Math.max(a / 2, b, c);
        g.globalAlpha = 0.05 + 0.14 * Math.max(0, level);
        g.fillStyle = cols[k];
        g.beginPath(); g.arc(x, y, 3.2, 0, 6.283); g.fill();
      }
    }
    g.globalAlpha = 1;
  };
  requestAnimationFrame(tick);
}
