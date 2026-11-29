// usage: RENDER_NODE_MODULES=<dir containing three/> node render.js [outdir]
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
const HERE = __dirname, OUTDIR = process.argv[2] || path.join(HERE, 'renders');
const THREE_DIR = path.join(process.env.RENDER_NODE_MODULES, 'three');
const mime = f => f.endsWith('.js') ? 'text/javascript' : f.endsWith('.json') ? 'application/json' : f.endsWith('.html') ? 'text/html' : 'application/octet-stream';
const T = [-6, -14, 34]; // look-at target (roughly the figure centre)
const views = [
  ['01_front_like_photo', 'parts.json', { cam: [20, -380, 110], target: T, fov: 24 }],
  ['02_left_front', 'parts.json', { cam: [240, -260, 120], target: T, fov: 26 }],
  ['03_right_front', 'parts.json', { cam: [-260, -250, 110], target: T, fov: 26 }],
  ['04_back', 'parts.json', { cam: [-20, 380, 120], target: T, fov: 24 }],
  ['05_left_side', 'parts.json', { cam: [380, -10, 60], target: T, fov: 24 }],
  ['06_right_side', 'parts.json', { cam: [-380, -10, 60], target: T, fov: 24 }],
  ['07_top', 'parts.json', { cam: [0, -60, 440], target: T, fov: 26 }],
  ['08_face_closeup', 'parts.json', { cam: [30, -190, 75], target: [0, -34, 46], fov: 20 }],
  ['11_back_three_quarter', 'parts.json', { cam: [-230, 300, 130], target: T, fov: 26 }],
  ['12_cape_side_low', 'parts.json', { cam: [-300, 220, 25], target: [-5, 5, 28], fov: 26 }],
  ['13_emblem_closeup', 'parts.json', { cam: [0, 190, 40], target: [0, 20, 30], fov: 22 }],
  ['14_right_hind_foot', 'parts.json', { cam: [-150, -90, 70], target: [-55, 10, 3], fov: 24 }],
  ['15_left_hind_foot', 'parts.json', { cam: [90, -130, 70], target: [30, -14, 3], fov: 24 }],
  ['16_neck_cord_bell', 'parts.json', { cam: [30, -190, 40], target: [0, -30, 32], fov: 20 }],
  ['17_neck_cord_side', 'parts.json', { cam: [-180, -90, 45], target: [0, -24, 34], fov: 22 }],
  ['18_pole_grip', 'parts.json', { cam: [60, -200, 80], target: [44, -16, 64], fov: 20 }],
  ['19_pole_grip_back', 'parts.json', { cam: [-40, 120, 90], target: [44, -16, 66], fov: 22 }],
  ['09_overhang_check_front', 'overhang.json', { cam: [200, -260, 60], target: T, fov: 26 }],
  ['10_overhang_check_below', 'overhang.json', { cam: [120, -160, -20], target: [-5, -10, 30], fov: 32, hideTable: true }],
  ['20_overhang_check_grip', 'overhang.json', { cam: [90, -120, 20], target: [40, -14, 60], fov: 24, hideTable: true }],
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
