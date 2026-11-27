// usage: RENDER_NODE_MODULES=<dir containing three/> node render.js [outdir]
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
const HERE = __dirname, OUTDIR = process.argv[2] || path.join(HERE, 'renders');
const THREE_DIR = path.join(process.env.RENDER_NODE_MODULES, 'three');
const mime = f => f.endsWith('.js') ? 'text/javascript' : f.endsWith('.json') ? 'application/json' : f.endsWith('.html') ? 'text/html' : 'application/octet-stream';
const T = [8, -8, 26]; // look-at target (roughly the figure centre)
const views = [
  // [file, manifest, view]
  ['01_hero_left_front', 'parts.json', { cam: [250, -230, 120], target: T, fov: 26 }],   // like product photo 2
  ['02_front', 'parts.json', { cam: [0, -360, 70], target: T, fov: 24 }],
  ['03_right_front', 'parts.json', { cam: [-270, -200, 90], target: T, fov: 26 }],       // like photo 4
  ['04_back', 'parts.json', { cam: [20, 360, 90], target: T, fov: 24 }],                 // like photo 3 (emblem)
  ['05_left_side', 'parts.json', { cam: [360, 0, 60], target: T, fov: 24 }],
  ['06_top', 'parts.json', { cam: [0, -50, 420], target: T, fov: 26 }],
  ['07_head_closeup', 'parts.json', { cam: [70, -170, 80], target: [-2, -40, 40], fov: 22 }],
  ['08_emblem_closeup', 'parts.json', { cam: [0, 150, 45], target: [0, 20, 33], fov: 22 }],
  ['09_overhang_check_front', 'overhang.json', { cam: [220, -240, 40], target: T, fov: 26 }],
  ['10_overhang_check_below', 'overhang.json', { cam: [160, -60, -10], target: [10, 0, 25], fov: 30, hideTable: true }],
];
(async () => {
  fs.mkdirSync(OUTDIR, { recursive: true });
  const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const route = async page => page.route('http://local/**', r => {
    const u = new URL(r.request().url()).pathname;
    const f = u.startsWith('/three/') ? path.join(THREE_DIR, u.slice(7)) : path.join(HERE, u === '/' ? 'render.html' : u);
    if (!fs.existsSync(f)) return r.fulfill({ status: 404, body: 'nf' });
    r.fulfill({ status: 200, contentType: mime(f), body: fs.readFileSync(f) });
  });
  const pages = {};
  for (const [name, man, v] of views) {
    if (!pages[man]) {
      const page = await browser.newPage({ viewport: { width: 1600, height: 1100 } });
      page.on('pageerror', e => console.log('pageerror:', e.message));
      await route(page);
      await page.goto('http://local/?m=' + man);
      await page.waitForFunction('window.ready === true', null, { timeout: 300000 });
      pages[man] = page;
    }
    const page = pages[man];
    await page.evaluate(v => { window.setView(v); }, v);
    await page.locator('canvas').screenshot({ path: path.join(OUTDIR, name + '.png') });
    console.log('rendered', name);
  }
  await browser.close();
})();
