// charts.mjs: the README's bar charts, in the Caistro Labs card style (a rounded near-white plate
// with a hairline edge, a warm wash rising from the bottom, the caistro labs lockup, a Geist Pixel
// title with its key phrase in orange, thin rounded bars against the machine's memory line).
// Each chart has a light and a dark version for GitHub's two themes, and type large enough to
// read on a phone (1600 px wide, shown about 360 px wide there).
//
// Every figure is a measured one, copied from the file named beside it; nothing is derived.
//
// Run: NODE_PATH=<node_modules with playwright> PW_CHROME=<chromium, optional> \
//   node charts.mjs OUT_DIR --fonts DIR
// DIR holds GeistPixel-Square.woff2, Geist-Regular.woff2, Geist-Medium.woff2, GeistMono-var.woff2
// and caistro-lockup.svg (the site's lockup). Writes OUT_DIR/<name>-light.png and -dark.png.

import { readFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const argv = process.argv.slice(2);
const OUT = argv[0];
const FONTS = argv[argv.indexOf('--fonts') + 1];
mkdirSync(OUT, { recursive: true });

// ── data ──
// docs/bench.md, the Qwen2.5-72B row (Poros, efficient, default): RTX 4090, 8 rows of 512 tokens a
// step, LoRA rank 16; and "Qwen2.5-72B's 4-bit weights alone are 41.4 GiB".
const BIG = { weights: 41.4, reserved: 13.5, step: '17.7 s', card: 24 };
// poros/recipes/certified.json, the mac-* recipes on the Apple M4 with 16 GB (memory_peak_gib,
// rounded up to the tenth as docs/bench.md's Certified runs table shows it; s_per_step)
const MAC = [
  { n: 'Qwen2.5-0.5B', v: 2.3, s: '0.7 s' },
  { n: 'Qwen2.5-7B', v: 4.4, s: '5.6 s' },
  { n: 'Qwen2.5-32B', v: 7.2, s: '17.9 s' },
  { n: 'Qwen3-30B-A3B', v: 9.1, s: '18.5 s' },
  { n: 'Qwen2.5-72B', v: 11.4, s: '41.0 s', hot: true },
];
const VERSION = '1.0.1';

// ── the two themes: light from the posted cards, dark from the site's night tokens ──
const THEMES = {
  light: { plate: '#FCFBFC', edge: '#D5D9DB', ink: '#161616', ink2: '#2A2A2A', sub: '#767676', label: '#8A8A8A',
    value: '#767676', track: '#EEEEEC', bar: '#CFCFCF', sig: '#FF6B35', line: '#161616', wash: 1, lockup: '#161616' },
  dark: { plate: '#161616', edge: '#2E2E2E', ink: '#EDEDEB', ink2: '#DCDCDA', sub: '#9C9C99', label: '#8C8C89',
    value: '#A3A3A0', track: '#262625', bar: '#4C4C4A', sig: '#FF6B35', line: '#EDEDEB', wash: 0.11, lockup: '#EDEDEB' },
};

const b64 = (f) => readFileSync(join(FONTS, f)).toString('base64');
const FACES = `@font-face{font-family:'GPX';src:url(data:font/woff2;base64,${b64('GeistPixel-Square.woff2')}) format('woff2')}
@font-face{font-family:'GS';font-weight:400;src:url(data:font/woff2;base64,${b64('Geist-Regular.woff2')}) format('woff2')}
@font-face{font-family:'GS';font-weight:500;src:url(data:font/woff2;base64,${b64('Geist-Medium.woff2')}) format('woff2')}
@font-face{font-family:'GM';font-weight:100 900;src:url(data:font/woff2;base64,${b64('GeistMono-var.woff2')}) format('woff2')}`;
const LOCKUP = readFileSync(join(FONTS, 'caistro-lockup.svg'), 'utf8').replace(/^[\s\S]*?<svg[^>]*>/, '').replace(/<\/svg>\s*$/, '');

const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const PX = 'font-family="GPX, ui-monospace, monospace"', SANS = 'font-family="GS, Arial, sans-serif"', MONO = 'font-family="GM, ui-monospace, monospace"';

function chart(T, w, h, draw) {
  const line = (x, y, runs, anchor = 'start') => `<text x="${x}" y="${y}" text-anchor="${anchor}">${runs.map(([t, o]) =>
    `<tspan ${o.font || PX} font-size="${o.size}" fill="${o.fill || T.ink}"${o.weight ? ` font-weight="${o.weight}"` : ''}${o.dx ? ` dx="${o.dx}"` : ''}>${esc(t)}</tspan>`).join('')}</text>`;
  const lockup = LOCKUP.replace(/fill="#161616"/g, `fill="${T.lockup}"`);
  const r = 40;
  const body = draw({ T, line, lockup });
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
<defs><style>${FACES}
text{font-feature-settings:"liga" 0}</style>
<clipPath id="plate"><rect x="1" y="1" width="${w - 2}" height="${h - 2}" rx="${r}"/></clipPath>
<linearGradient id="wash" x1="0" y1="0" x2="1" y2="0">
  <stop offset="0" stop-color="#F9D7CC"/><stop offset="0.16" stop-color="#F7D8D6"/><stop offset="0.3" stop-color="#F3DAE4"/>
  <stop offset="0.48" stop-color="#EEDEF8"/><stop offset="0.68" stop-color="#E4E1FC"/><stop offset="0.86" stop-color="#DCE4FA"/><stop offset="1" stop-color="#DEE3F8"/>
</linearGradient>
<linearGradient id="rise" x1="0" y1="0" x2="0" y2="1">
  <stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset="0.56" stop-color="#fff" stop-opacity="0"/>
  <stop offset="0.72" stop-color="#fff" stop-opacity="0.16"/><stop offset="0.85" stop-color="#fff" stop-opacity="0.6"/><stop offset="1" stop-color="#fff" stop-opacity="1"/>
</linearGradient>
<mask id="risemask" maskUnits="userSpaceOnUse" x="0" y="0" width="${w}" height="${h}"><rect width="${w}" height="${h}" fill="url(#rise)"/></mask>
</defs>
<g clip-path="url(#plate)"><rect width="${w}" height="${h}" fill="${T.plate}"/><rect width="${w}" height="${h}" fill="url(#wash)" mask="url(#risemask)" opacity="${T.wash}"/></g>
<rect x="1" y="1" width="${w - 2}" height="${h - 2}" rx="${r}" fill="none" stroke="${T.edge}" stroke-width="2"/>
${body}
</svg>`;
}

const L = 92, R = 1508;
// the top row: the lockup left, "Poros 1.0.1" right
const head = ({ T, line, lockup }) => `<g transform="translate(${L} 72) scale(0.19)">${lockup}</g>`
  + line(R, 104, [['Poros ', { size: 40, fill: T.label }], [VERSION, { size: 40, fill: T.sig }]], 'end');
const bar = (T, x0, x1, y, fill) => `<line x1="${x0 + 9}" y1="${y}" x2="${Math.max(x1 - 9, x0 + 9)}" y2="${y}" stroke="${fill}" stroke-width="18" stroke-linecap="round"/>`;

// 1. Qwen2.5-72B on one RTX 4090: its 4-bit weights against the GPU memory Poros reserves
function big(ctx) {
  const { T, line } = ctx;
  let b = head(ctx);
  b += line(L, 258, [['Qwen2.5-72B in ', { size: 92 }], [`${BIG.reserved} GiB`, { size: 92, fill: T.sig }]]);
  b += line(L, 334, [[`LoRA on one 24 GB RTX 4090, ${BIG.step} a step of 8 rows of 512 tokens.`, { size: 40, fill: T.sub, font: SANS }]]);
  const max = 44, X = (v) => L + (v / max) * (R - L), cx = X(BIG.card);
  const rows = [
    { y: 580, label: '4-bit weights', note: 'the whole model', v: BIG.weights, fill: T.bar, vfill: T.value },
    { y: 756, label: 'Poros', note: 'VRAM reserved', v: BIG.reserved, fill: T.sig, vfill: T.ink },
  ];
  // the card's memory: a line at 24 GB across both rows
  b += `<rect x="${cx - 1.5}" y="474" width="3" height="${756 + 52 - 474}" fill="${T.line}"/>`;
  b += line(cx, 454, [['24 GB card', { size: 40 }]], 'middle');
  for (const r of rows) {
    b += line(L, r.y - 48, [[r.label, { size: 60, fill: r.vfill === T.ink ? T.ink : T.ink2 }], [r.note, { size: 36, fill: T.label, font: SANS, dx: 24 }]]);
    b += line(R, r.y - 48, [[r.v.toFixed(1), { size: 66, fill: r.vfill }], [' GiB', { size: 34, fill: T.label, font: SANS }]], 'end');
    b += bar(T, L, R, r.y, T.track);
    b += bar(T, L, X(r.v), r.y, r.fill);
  }
  return b;
}

// 2. the five built-in Mac recipes on a 16 GB M4: peak unified memory against the Mac's 16 GB
function mac(ctx) {
  const { T, line } = ctx;
  let b = head(ctx);
  b += line(L, 258, [['Five models on a ', { size: 92 }], ['16 GB Mac', { size: 92, fill: T.sig }]]);
  b += line(L, 334, [['Peak memory of the built-in recipes on an M4 Mac, one per model.', { size: 40, fill: T.sub, font: SANS }]]);
  const x1 = 1220, vx = 1262, X = (v) => L + (v / 16) * (x1 - L), y0 = 600, pitch = 142;
  MAC.forEach((r, i) => {
    const y = y0 + i * pitch;
    b += line(L, y - 40, [[r.n, { size: 52, fill: r.hot ? T.ink : T.ink2 }]]);
    b += `<text x="${x1 - 24}" y="${y - 40}" text-anchor="end" ${MONO} font-size="35" fill="${r.hot ? T.ink2 : T.label}">${esc(r.s)}</text>`;
    b += bar(T, L, x1, y, T.track);
    b += bar(T, L, X(r.v), y, r.hot ? T.sig : T.bar);
    b += line(vx, y + 19, [[r.v.toFixed(1), { size: 58, fill: r.hot ? T.ink : T.value }], [' GiB', { size: 32, fill: T.label, font: SANS }]]);
  });
  const top = y0 - 124, bot = y0 + (MAC.length - 1) * pitch + 50;
  b += `<rect x="${x1 + 1.5}" y="${top}" width="3" height="${bot - top}" fill="${T.line}"/>`;
  b += line(x1 + 3, top - 22, [['16 GB', { size: 40 }]], 'middle');
  b += line(L, bot + 108, [['Seconds per update', { size: 36, fill: T.ink2, font: SANS, weight: 500 }],
    [' at the right. Rows of 128 tokens; 256 for the 0.5B and 7B.', { size: 36, fill: T.sub, font: SANS }]]);
  return b;
}

const FIGS = [['readme-72b-4090', big, 1600, 866], ['readme-mac-16gb', mac, 1600, 1392]];
const browser = await chromium.launch(process.env.PW_CHROME ? { executablePath: process.env.PW_CHROME } : {});
for (const [name, fn, w, h] of FIGS) {
  for (const theme of ['light', 'dark']) {
    const page = await browser.newPage({ viewport: { width: w, height: h }, deviceScaleFactor: 1 });
    await page.setContent(`<!doctype html><html><body style="margin:0;background:transparent">${chart(THEMES[theme], w, h, fn)}</body></html>`);
    await page.evaluate(async () => { await document.fonts.ready; for (const f of document.fonts) await f.load(); });
    await page.waitForTimeout(60);
    const out = join(OUT, `${name}-${theme}.png`);
    await page.screenshot({ path: out, omitBackground: true, clip: { x: 0, y: 0, width: w, height: h } });
    await page.close();
    console.log('wrote', out);
  }
}
await browser.close();
