// usage: node render.js <outdir> ; requires three in RENDER_NODE_MODULES
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
const HERE = __dirname, OUTDIR = process.argv[2] || path.join(HERE, 'renders');
const THREE_DIR = path.join(process.env.RENDER_NODE_MODULES, 'three');
const mime = f => f.endsWith('.js') ? 'text/javascript' : f.endsWith('.json') ? 'application/json' : f.endsWith('.html') ? 'text/html' : 'application/octet-stream';
const backRow = ['chef', 'wavy', 'chick'], frontRow = ['long_brown', 'long_blonde', 'short_brown'];
const figs = [...backRow, ...frontRow];
// figure world positions (from generate.py LAYOUT) for the lineup view
const pos = { chef: [-32, 35, 30], wavy: [0, 35, 30], chick: [32, 35, 30], long_brown: [-32, -6, 18], long_blonde: [0, -6, 18], short_brown: [32, -6, 18] };
const lineup = {}; figs.forEach((f, i) => { const p = pos[f]; lineup[f] = [-75 + i * 30 - p[0], -p[1], -p[2]]; });
const views = [
  ['01_hero_front_three_quarter', { cam: [-150, -330, 150], target: [0, 8, 32], fov: 26 }],
  ['02_front', { cam: [0, -420, 70], target: [0, 10, 36], fov: 22 }],
  ['03_right_three_quarter_low', { cam: [230, -250, 70], target: [0, 8, 34], fov: 24 }],
  ['04_left_side', { cam: [-430, 15, 60], target: [0, 10, 34], fov: 22 }],
  ['05_back_three_quarter', { cam: [190, 320, 170], target: [0, 10, 30], fov: 26 }],
  ['06_top_down', { cam: [0, -60, 470], target: [0, 8, 20], fov: 24 }],
  ['07_front_row_closeup', { cam: [-25, -190, 70], target: [0, -6, 36], fov: 24 }],
  ['08_back_row_closeup', { cam: [20, -170, 110], target: [0, 30, 50], fov: 24 }],
  ['09_couch_only_sockets', { show: ['couch'], cam: [-140, -250, 230], target: [0, 8, 15], fov: 26 }],
  ['10_figure_lineup_front', { show: figs, offset: lineup, cam: [0, -300, 70], target: [0, 0, 18], fov: 24 }],
  ['11_figure_lineup_back', { show: figs, offset: lineup, cam: [0, 300, 80], target: [0, 0, 18], fov: 24 }],
];
(async () => {
  fs.mkdirSync(OUTDIR, { recursive: true });
  const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1600, height: 1100 } });
  page.on('console', m => { if (m.type() === 'error') console.log('console:', m.text()); });
  page.on('pageerror', e => console.log('pageerror:', e.message));
  await page.route('http://local/**', route => {
    const u = new URL(route.request().url()).pathname;
    const f = u.startsWith('/three/') ? path.join(THREE_DIR, u.slice(7)) : path.join(HERE, u === '/' ? 'render.html' : u);
    if (!fs.existsSync(f)) return route.fulfill({ status: 404, body: 'nf ' + f });
    route.fulfill({ status: 200, contentType: mime(f), body: fs.readFileSync(f) });
  });
  await page.goto('http://local/');
  await page.waitForFunction('window.ready === true', null, { timeout: 180000 });
  for (const [name, v] of views) {
    await page.evaluate(v => window.setView(v), v);
    await page.locator('canvas').screenshot({ path: path.join(OUTDIR, name + '.png') });
    console.log('rendered', name);
  }
  await browser.close();
})();
