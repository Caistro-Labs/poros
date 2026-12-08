// screens.mjs: draw a screen that capture.py kept (a real `poros` command's own output) as a PNG.
//
// Every cell is drawn with the character and the colors the program asked for. The terminal's
// own colors (what capture.py answered when the program asked) fill the cells it left at their
// default. Text is set in Geist Mono; block elements (the logo card, the loss chart) and the rules are
// drawn as shapes filling their cell, the way a terminal draws them, so they tile without gaps.
// The only changes are a crop to rows and columns and the plate around the screen.
//
// Run: NODE_PATH=<node_modules with playwright> PW_CHROME=<chromium, optional> \
//   node screens.mjs IN.json OUT.png --fonts DIR [--rows A:B] [--cols A:B] [--width 1600]
// DIR holds GeistMono-var.woff2.

import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');

const argv = process.argv.slice(2);
const opt = (name, dflt) => { const i = argv.indexOf(`--${name}`); return i >= 0 ? argv[i + 1] : dflt; };
const [inPath, outPath] = argv;
const shot = JSON.parse(readFileSync(inPath, 'utf8'));
const range = (s, n) => { if (!s) return [0, n]; const [a, b] = s.split(':').map((v) => (v === '' ? null : +v)); return [a ?? 0, b ?? n]; };
const [r0, r1] = range(opt('rows'), shot.rows);
const [c0, c1] = range(opt('cols'), shot.cols);
const fonts = opt('fonts');
const W = +opt('width', 1600);

const hex = (c) => '#' + c.map((v) => v.toString(16).padStart(2, '0')).join('');
const INK = hex(shot.ink), GROUND = hex(shot.ground);
const dark = shot.ground.reduce((a, b) => a + b, 0) < 384;
// pyte keeps the 16 ANSI names; Poros writes 24-bit colors, so these stand only for a stray one
const NAMED = { black: '#161616', red: '#e5484d', green: '#2f9e5b', brown: '#b07d1a', yellow: '#b07d1a',
  blue: '#3b6fd8', magenta: '#a04ab8', cyan: '#1f9bb0', white: '#a0a0a0' };
const color = (c, dflt) => (c === 'default' ? dflt : /^[0-9a-f]{6}$/i.test(c) ? '#' + c : NAMED[c] || dflt);

// the cell box, from the width: 0.6 em a column in Geist Mono
const padX = 64, padY = 56;
const cols = c1 - c0, rows = r1 - r0;
const cw = (W - 2 * padX) / cols;
const fs = cw / 0.6;
const ch = Math.round(fs * 1.32);  // a whole pixel, so rows meet with no seam
const H = Math.round(rows * ch + 2 * padY);

// block elements: which quarters of the cell each fills (tl, tr, bl, br), and the eighths
const QUAD = { '▀': 'tltr', '▄': 'blbr', '▌': 'tlbl', '▐': 'trbr', '▖': 'bl', '▗': 'br', '▘': 'tl', '▝': 'tr',
  '▙': 'tlblbr', '▚': 'tlbr', '▛': 'tltrbl', '▜': 'tltrbr', '▞': 'trbl', '▟': 'trblbr', '█': 'tltrblbr' };
const LOWER = { '▁': 1, '▂': 2, '▃': 3, '▄': 4, '▅': 5, '▆': 6, '▇': 7, '█': 8 };
const LEFT = { '▏': 1, '▎': 2, '▍': 3, '▌': 4, '▋': 5, '▊': 6, '▉': 7 };
const RULE = { '─': [0.5, 1], '━': [0.5, 2.2], '│': [1, 0.5], '┃': [2.2, 0.5] };

// cells snap to whole pixels, so neighbouring blocks meet with no seam
const CX = (i) => Math.round(padX + i * cw), CY = (j) => padY + j * ch;
const rect = (x, y, w, h, fill) => `<rect x="${x.toFixed(2)}" y="${y.toFixed(2)}" width="${w.toFixed(2)}" height="${h.toFixed(2)}" fill="${fill}"/>`;

let body = '';
for (let y = r0; y < r1; y++) {
  const row = shot.cells[y];
  for (let x = c0; x < c1; x++) {
    const cell = row[x];
    let fg = color(cell.fg, INK), bg = color(cell.bg, GROUND);
    if (cell.r) [fg, bg] = [bg, fg];
    const X = CX(x - c0), X2 = CX(x - c0 + 1), w = X2 - X, Y = CY(y - r0);
    if (bg !== GROUND) body += rect(X, Y, w, ch, bg);
    const c = cell.c;
    if (!c || c === ' ') continue;
    if (c in LOWER && c !== '█' && c !== '▄') {
      const h = Math.round((ch * LOWER[c]) / 8);
      body += rect(X, Y + ch - h, w, h, fg);
    } else if (c in QUAD) {
      const q = QUAD[c], xm = Math.round(X + w / 2), ym = Y + Math.round(ch / 2);
      for (const [k, xa, xb, ya, yb] of [['tl', X, xm, Y, ym], ['tr', xm, X2, Y, ym], ['bl', X, xm, ym, Y + ch], ['br', xm, X2, ym, Y + ch]]) {
        if (q.includes(k)) body += rect(xa, ya, xb - xa, yb - ya, fg);
      }
    } else if (c in LEFT) {
      body += rect(X, Y, Math.round((w * LEFT[c]) / 8), ch, fg);
    } else if (c in RULE) {
      const [a, t] = RULE[c], th = Math.max(2, Math.round((fs / 16) * t));
      if (a === 0.5) body += rect(X, Y + Math.round(ch / 2 - th / 2), w, th, fg);
      else body += rect(Math.round(X + w / 2 - th / 2), Y, th, ch, fg);
    } else {
      const esc = c.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
      body += `<text x="${(X + w / 2).toFixed(2)}" y="${(Y + ch * 0.5).toFixed(2)}" fill="${fg}"${cell.b ? ' font-weight="600"' : ''}${cell.i ? ' font-style="italic"' : ''}>${esc}</text>`;
      if (cell.u) body += rect(X, Y + Math.round(ch * 0.86), w, 2, fg);
    }
  }
}

// the images Poros placed (its arch, the loss chart: kitty PNGs over c by r cells), drawn over
// their cells, as the terminal draws them
for (const im of [...(shot.images || [])].sort((a, b) => (a.z || 0) - (b.z || 0))) {
  const w = im.cols || 2, h = im.rows || 1;
  if (im.row < r0 || im.row + h > r1 + 0.01 || im.col < c0 || im.col + w > c1 + 0.01) continue;
  const X = padX + (im.col - c0) * cw, Y = padY + (im.row - r0) * ch;
  body += `<image href="data:image/png;base64,${im.png}" x="${X.toFixed(2)}" y="${Y.toFixed(2)}" width="${(w * cw).toFixed(2)}" height="${(h * ch).toFixed(2)}" preserveAspectRatio="none"/>`;
}

const edge = dark ? 'rgba(255,255,255,0.10)' : 'rgba(22,22,22,0.10)';
const font = `@font-face{font-family:'GM';font-weight:100 900;src:url(data:font/woff2;base64,${readFileSync(join(fonts, 'GeistMono-var.woff2')).toString('base64')}) format('woff2')}`;
const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
<defs><style>${font}
text{font-family:GM,'DejaVu Sans Mono',monospace;font-size:${fs.toFixed(2)}px;text-anchor:middle;dominant-baseline:central;font-variant-ligatures:none;font-feature-settings:"calt" 0,"liga" 0}</style>
<clipPath id="plate"><rect x="1" y="1" width="${W - 2}" height="${H - 2}" rx="30"/></clipPath></defs>
<g clip-path="url(#plate)"><rect width="${W}" height="${H}" fill="${GROUND}"/>${body}</g>
<rect x="1" y="1" width="${W - 2}" height="${H - 2}" rx="30" fill="none" stroke="${edge}" stroke-width="2"/>
</svg>`;

const browser = await chromium.launch(process.env.PW_CHROME ? { executablePath: process.env.PW_CHROME } : {});
const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
await page.setContent(`<!doctype html><html><body style="margin:0;background:transparent">${svg}</body></html>`);
await page.evaluate(async () => { await document.fonts.ready; for (const f of document.fonts) await f.load(); });
await page.waitForTimeout(60);
await page.screenshot({ path: outPath, omitBackground: true, clip: { x: 0, y: 0, width: W, height: H } });
await browser.close();
console.log('wrote', outPath, W, 'x', H);
