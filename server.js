'use strict';

const express = require('express');
const compression = require('compression');
const QRCode = require('qrcode');
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');

const PORT = process.env.PORT || 3000;
// Bind IPv4 explicitly: on Windows an IPv6 listener can silently coexist with another app's IPv4 listener on the same port
const HOST = process.env.HOST || '0.0.0.0';
// Vercel's project filesystem is read-only and does not include the ignored local data folders.
// Use its writable scratch directory there; local runs continue using ./data by default.
const DATA_DIR = process.env.DATA_DIR || (process.env.VERCEL
  ? path.join('/tmp', 'abcdrybasin-events')
  : path.join(__dirname, 'data'));
const DB_FILE = path.join(DATA_DIR, 'db.json');
const SEED_FILE = path.join(__dirname, 'data', 'seed.json');
const UPLOAD_DIR = path.join(DATA_DIR, 'uploads');
const FARM_FILE = path.join(DATA_DIR, 'farm-layout.json');
const DASHBOARD_FILE = path.join(DATA_DIR, 'farm-dashboard.json');
// Optional: lets sensors / scripts update the farm dashboard with `Authorization: Bearer <token>`
const FARM_SENSOR_TOKEN = process.env.FARM_SENSOR_TOKEN || '';
const MODELS_DIR = path.join(DATA_DIR, 'farm-models'); // 3D models uploaded in the farm editor (.glb)
const MODELS_FILE = path.join(MODELS_DIR, 'models.json');
const SESSION_TTL_MS = 1000 * 60 * 60 * 12; // 12h
const COOKIE = 'abcd_admin';

fs.mkdirSync(UPLOAD_DIR, { recursive: true });
fs.mkdirSync(MODELS_DIR, { recursive: true });

/* ---------------------------------------------------------------- storage */

function hashPassword(password, salt = crypto.randomBytes(16).toString('hex')) {
  const hash = crypto.scryptSync(password, salt, 64).toString('hex');
  return `${salt}:${hash}`;
}

function verifyPassword(password, stored) {
  const [salt, hash] = String(stored).split(':');
  if (!salt || !hash) return false;
  const test = crypto.scryptSync(password, salt, 64);
  const known = Buffer.from(hash, 'hex');
  return known.length === test.length && crypto.timingSafeEqual(known, test);
}

function loadDb() {
  if (!fs.existsSync(DB_FILE)) {
    const seed = JSON.parse(fs.readFileSync(SEED_FILE, 'utf8'));
    seed.admin = {
      username: process.env.ADMIN_USER || 'admin',
      passwordHash: hashPassword(process.env.ADMIN_PASSWORD || 'admin123'),
      isDefault: !process.env.ADMIN_PASSWORD
    };
    seed.secret = crypto.randomBytes(32).toString('hex');
    saveDb(seed);
    return seed;
  }
  return JSON.parse(fs.readFileSync(DB_FILE, 'utf8'));
}

function saveDb(data) {
  const tmp = `${DB_FILE}.${process.pid}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(data, null, 2));
  fs.renameSync(tmp, DB_FILE);
}

let db = loadDb();
const commit = () => saveDb(db);
const newId = (prefix) => `${prefix}${crypto.randomBytes(5).toString('hex')}`;

function publicContent() {
  const { event, features, days, partners } = db;
  return { event, features, days, partners };
}

/* ---------------------------------------------------------------- sessions */

function sign(value) {
  return crypto.createHmac('sha256', db.secret).update(value).digest('hex');
}

function makeToken(username) {
  const payload = Buffer.from(JSON.stringify({ u: username, exp: Date.now() + SESSION_TTL_MS })).toString('base64url');
  return `${payload}.${sign(payload)}`;
}

function readToken(token) {
  if (!token || !token.includes('.')) return null;
  const [payload, sig] = token.split('.');
  const expected = sign(payload);
  if (sig.length !== expected.length || !crypto.timingSafeEqual(Buffer.from(sig), Buffer.from(expected))) return null;
  try {
    const data = JSON.parse(Buffer.from(payload, 'base64url').toString());
    return data.exp > Date.now() && data.u === db.admin.username ? data : null;
  } catch {
    return null;
  }
}

function getCookie(req, name) {
  const raw = req.headers.cookie || '';
  for (const part of raw.split(';')) {
    const [k, ...v] = part.trim().split('=');
    if (k === name) return decodeURIComponent(v.join('='));
  }
  return null;
}

function setSessionCookie(req, res, token, maxAgeMs) {
  const secure = req.secure || req.headers['x-forwarded-proto'] === 'https';
  res.setHeader('Set-Cookie',
    `${COOKIE}=${token}; Path=/; HttpOnly; SameSite=Strict; Max-Age=${Math.floor(maxAgeMs / 1000)}${secure ? '; Secure' : ''}`);
}

function requireAdmin(req, res, next) {
  const session = readToken(getCookie(req, COOKIE));
  if (!session) return res.status(401).json({ error: 'Not authenticated' });
  req.admin = session;
  next();
}

// Simple brute-force protection: 8 failed attempts per IP per 15 minutes.
const attempts = new Map();
function tooManyAttempts(ip) {
  const a = attempts.get(ip);
  if (!a || a.reset < Date.now()) return false;
  return a.count >= 8;
}
function recordFailure(ip) {
  const a = attempts.get(ip);
  if (!a || a.reset < Date.now()) attempts.set(ip, { count: 1, reset: Date.now() + 15 * 60 * 1000 });
  else a.count++;
}

/* ---------------------------------------------------------------- helpers */

const str = (v, max = 2000) => (v === undefined || v === null ? '' : String(v).slice(0, max).trim());
const bool = (v) => v === true || v === 'true' || v === 1;

const EVENT_FIELDS = ['logo', 'seminarTitle', 'title', 'programTitle', 'dateLabel', 'dateSub', 'timeLabel',
  'location', 'heroImage', 'registerLabel', 'registerUrl', 'registerText', 'email'];

function cleanFeature(b) {
  return { title: str(b.title, 120), subtitle: str(b.subtitle, 200) };
}
function cleanDay(b) {
  return { title: str(b.title, 200) };
}
function cleanSession(b) {
  return {
    type: b.type === 'break' ? 'break' : 'session',
    start: str(b.start, 10),
    end: str(b.end, 10),
    title: str(b.title, 400),
    speaker: str(b.speaker, 300)
  };
}
// Logo height in px; null means "use the site's default size"
const size = (v) => {
  const n = Math.round(Number(v));
  return v === null || v === '' || v === undefined || !Number.isFinite(n) ? null : Math.min(300, Math.max(16, n));
};
function cleanPartner(b) {
  return {
    name: str(b.name, 200), logo: str(b.logo, 500), url: str(b.url, 500),
    header: bool(b.header), footer: bool(b.footer),
    headerSize: size(b.headerSize), footerSize: size(b.footerSize)
  };
}

function reorder(list, ids) {
  if (!Array.isArray(ids)) return false;
  const byId = new Map(list.map((x) => [x.id, x]));
  if (ids.length !== list.length || !ids.every((id) => byId.has(id))) return false;
  list.splice(0, list.length, ...ids.map((id) => byId.get(id)));
  return true;
}

// Generic CRUD routes for a top-level list in the db.
function crudRoutes(router, name, prefix, clean, getList = () => db[name]) {
  router.post(`/${name}`, (req, res) => {
    const item = { id: newId(prefix), ...clean(req.body) };
    getList().push(item);
    commit();
    res.status(201).json(item);
  });
  router.put(`/${name}/:id`, (req, res) => {
    const item = getList().find((x) => x.id === req.params.id);
    if (!item) return res.status(404).json({ error: 'Not found' });
    Object.assign(item, clean({ ...item, ...req.body }));
    commit();
    res.json(item);
  });
  router.delete(`/${name}/:id`, (req, res) => {
    const list = getList();
    const i = list.findIndex((x) => x.id === req.params.id);
    if (i < 0) return res.status(404).json({ error: 'Not found' });
    list.splice(i, 1);
    commit();
    res.json({ ok: true });
  });
  router.post(`/${name}-order`, (req, res) => {
    if (!reorder(getList(), req.body.ids)) return res.status(400).json({ error: 'Invalid order' });
    commit();
    res.json({ ok: true });
  });
}

/* ---------------------------------------------------------------- app */

const app = express();
app.disable('x-powered-by');
app.set('trust proxy', 1);
app.use(compression()); // gzip text (JS, JSON, HTML): three.js 1.3 MB -> ~0.3 MB
app.use(express.json({ limit: '12mb' }));
app.use((req, res, next) => { if (!req.body || typeof req.body !== 'object') req.body = {}; next(); });
app.use((req, res, next) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
  res.setHeader('X-Frame-Options', 'SAMEORIGIN');
  next();
});

// Public API
app.get('/api/content', (req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  res.json(publicContent());
});

// 3D farm layout (edited in /farm, saved by the admin). 204 = none saved, use the built-in default.
app.get('/api/farm', (req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  if (!fs.existsSync(FARM_FILE)) return res.status(204).end();
  res.type('application/json').send(fs.readFileSync(FARM_FILE, 'utf8'));
});

// Uploaded 3D models for the farm editor
function readModels() {
  try {
    return JSON.parse(fs.readFileSync(MODELS_FILE, 'utf8'));
  } catch {
    return [];
  }
}
function writeModels(list) {
  const tmp = `${MODELS_FILE}.${process.pid}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(list, null, 2));
  fs.renameSync(tmp, MODELS_FILE);
}
app.get('/api/farm/models', (req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  res.json(readModels());
});

// Farm dashboard (figures shown over the 3D farm)
function cleanDashboard(b) {
  if (!b || typeof b !== 'object') return null;
  const n = (v, min = -1e9, max = 1e9) => {
    const x = Number(v);
    return Number.isFinite(x) ? Math.min(max, Math.max(min, x)) : 0;
  };
  const rows = (list, max, map) => (Array.isArray(list) ? list : []).slice(0, max).filter((r) => r && typeof r === 'object').map(map);
  const w = b.weather && typeof b.weather === 'object' ? b.weather : {};
  const sensors = b.sensors && typeof b.sensors === 'object' ? b.sensors : {};
  return {
    title: str(b.title, 80), subtitle: str(b.subtitle, 120),
    weather: { condition: str(w.condition, 30), temp: n(w.temp, -60, 70), humidity: n(w.humidity, 0, 100), light: n(w.light, 0, 1e6),
      wind: n(w.wind, 0, 500) },
    gauges: rows(b.gauges, 6, (g) => ({ label: str(g.label, 40), value: n(g.value, 0, 100) })),
    kpis: rows(b.kpis, 12, (k) => ({ label: str(k.label, 40), value: n(k.value), unit: str(k.unit, 16), target: n(k.target) })),
    sensors: { title: str(sensors.title, 60), unit: str(sensors.unit, 16),
      bars: rows(sensors.bars, 16, (r) => ({ label: str(r.label, 30), value: n(r.value), max: n(r.max) || 100 })) },
    updatedAt: new Date().toISOString(),
  };
}
function readDashboard() {
  try {
    return JSON.parse(fs.readFileSync(DASHBOARD_FILE, 'utf8'));
  } catch {
    return null;
  }
}
function writeDashboard(d) {
  const tmp = `${DASHBOARD_FILE}.${process.pid}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(d));
  fs.renameSync(tmp, DASHBOARD_FILE);
}
app.get('/api/farm/dashboard', (req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  const d = readDashboard();
  if (!d) return res.status(204).end();
  res.json(d);
});
// Sensor feed: merge partial values, e.g. {"weather":{"temp":31.5},"kpis":[{"label":"Water use","value":12}]}
app.patch('/api/farm/dashboard', (req, res) => {
  const auth = req.headers.authorization || '';
  const okToken = FARM_SENSOR_TOKEN && auth === `Bearer ${FARM_SENSOR_TOKEN}`;
  if (!okToken && !readToken(getCookie(req, COOKIE))) return res.status(401).json({ error: 'Not authenticated' });
  const cur = readDashboard();
  if (!cur) return res.status(409).json({ error: 'Save a dashboard in the farm editor first' });
  const p = req.body || {};
  if (p.weather && typeof p.weather === 'object') Object.assign(cur.weather, p.weather);
  for (const key of ['gauges', 'kpis']) {
    for (const row of Array.isArray(p[key]) ? p[key] : []) {
      const t = cur[key].find((r) => r.label === row.label);
      if (t && row.value !== undefined) t.value = row.value;
    }
  }
  for (const row of Array.isArray(p.sensors?.bars) ? p.sensors.bars : []) {
    const t = cur.sensors.bars.find((r) => r.label === row.label);
    if (t && row.value !== undefined) t.value = row.value;
  }
  const clean = cleanDashboard(cur);
  writeDashboard(clean);
  res.json(clean);
});

app.get('/api/qr.svg', async (req, res) => {
  try {
    const svg = await QRCode.toString(db.event.registerUrl || ' ', { type: 'svg', margin: 1, color: { dark: '#0b1f3a', light: '#ffffff' } });
    res.type('image/svg+xml').setHeader('Cache-Control', 'no-cache');
    res.send(svg);
  } catch (e) {
    res.status(500).end();
  }
});

// Auth
app.post('/api/auth/login', (req, res) => {
  const ip = req.ip;
  if (tooManyAttempts(ip)) return res.status(429).json({ error: 'Too many attempts. Try again in a few minutes.' });
  const { username, password } = req.body || {};
  if (username !== db.admin.username || !verifyPassword(String(password || ''), db.admin.passwordHash)) {
    recordFailure(ip);
    return res.status(401).json({ error: 'Invalid username or password' });
  }
  attempts.delete(ip);
  setSessionCookie(req, res, makeToken(username), SESSION_TTL_MS);
  res.json({ ok: true, username, isDefault: !!db.admin.isDefault });
});

app.post('/api/auth/logout', (req, res) => {
  setSessionCookie(req, res, '', 0);
  res.json({ ok: true });
});

app.get('/api/auth/me', requireAdmin, (req, res) => {
  res.json({ username: db.admin.username, isDefault: !!db.admin.isDefault });
});

// Admin API
const admin = express.Router();
admin.use(requireAdmin);

admin.put('/event', (req, res) => {
  for (const key of EVENT_FIELDS) if (key in req.body) db.event[key] = str(req.body[key], 1000);
  if ('showQr' in req.body) db.event.showQr = bool(req.body.showQr);
  commit();
  res.json(db.event);
});

crudRoutes(admin, 'features', 'f', cleanFeature);
crudRoutes(admin, 'partners', 'p', cleanPartner);

// Days: creating a day starts with an empty session list
admin.post('/days', (req, res) => {
  const day = { id: newId('d'), ...cleanDay(req.body), sessions: [] };
  db.days.push(day);
  commit();
  res.status(201).json(day);
});
admin.put('/days/:id', (req, res) => {
  const day = db.days.find((d) => d.id === req.params.id);
  if (!day) return res.status(404).json({ error: 'Not found' });
  Object.assign(day, cleanDay({ ...day, ...req.body }));
  commit();
  res.json(day);
});
admin.delete('/days/:id', (req, res) => {
  const i = db.days.findIndex((d) => d.id === req.params.id);
  if (i < 0) return res.status(404).json({ error: 'Not found' });
  db.days.splice(i, 1);
  commit();
  res.json({ ok: true });
});
admin.post('/days-order', (req, res) => {
  if (!reorder(db.days, req.body.ids)) return res.status(400).json({ error: 'Invalid order' });
  commit();
  res.json({ ok: true });
});
admin.post('/days/:id/duplicate', (req, res) => {
  const day = db.days.find((d) => d.id === req.params.id);
  if (!day) return res.status(404).json({ error: 'Not found' });
  const copy = { id: newId('d'), title: `${day.title} (copy)`, sessions: day.sessions.map((s) => ({ ...s, id: newId('s') })) };
  db.days.splice(db.days.indexOf(day) + 1, 0, copy);
  commit();
  res.status(201).json(copy);
});

// Sessions (nested in days)
const findSession = (id) => {
  for (const day of db.days) {
    const i = day.sessions.findIndex((s) => s.id === id);
    if (i >= 0) return { day, i, session: day.sessions[i] };
  }
  return null;
};
admin.post('/days/:id/sessions', (req, res) => {
  const day = db.days.find((d) => d.id === req.params.id);
  if (!day) return res.status(404).json({ error: 'Day not found' });
  const session = { id: newId('s'), ...cleanSession(req.body) };
  day.sessions.push(session);
  commit();
  res.status(201).json(session);
});
admin.put('/sessions/:id', (req, res) => {
  const found = findSession(req.params.id);
  if (!found) return res.status(404).json({ error: 'Not found' });
  Object.assign(found.session, cleanSession({ ...found.session, ...req.body }));
  // Optionally move the session to another day
  if (req.body.dayId && req.body.dayId !== found.day.id) {
    const target = db.days.find((d) => d.id === req.body.dayId);
    if (target) {
      found.day.sessions.splice(found.i, 1);
      target.sessions.push(found.session);
    }
  }
  commit();
  res.json(found.session);
});
admin.delete('/sessions/:id', (req, res) => {
  const found = findSession(req.params.id);
  if (!found) return res.status(404).json({ error: 'Not found' });
  found.day.sessions.splice(found.i, 1);
  commit();
  res.json({ ok: true });
});
admin.post('/sessions/:id/duplicate', (req, res) => {
  const found = findSession(req.params.id);
  if (!found) return res.status(404).json({ error: 'Not found' });
  const copy = { ...found.session, id: newId('s') };
  found.day.sessions.splice(found.i + 1, 0, copy);
  commit();
  res.status(201).json(copy);
});
admin.post('/days/:id/sessions-order', (req, res) => {
  const day = db.days.find((d) => d.id === req.params.id);
  if (!day) return res.status(404).json({ error: 'Not found' });
  if (!reorder(day.sessions, req.body.ids)) return res.status(400).json({ error: 'Invalid order' });
  commit();
  res.json({ ok: true });
});

// Image upload (JSON body with a base64 data URL). SVG is refused on purpose: it can carry scripts.
const IMAGE_TYPES = { 'image/png': 'png', 'image/jpeg': 'jpg', 'image/webp': 'webp', 'image/gif': 'gif' };
admin.post('/upload', (req, res) => {
  const match = /^data:([\w/+.-]+);base64,(.+)$/.exec(String(req.body.data || ''));
  if (!match || !IMAGE_TYPES[match[1]]) return res.status(400).json({ error: 'Only PNG, JPG, WEBP or GIF images are allowed' });
  const buf = Buffer.from(match[2], 'base64');
  if (buf.length > 8 * 1024 * 1024) return res.status(413).json({ error: 'Image too large (max 8 MB)' });
  const name = `${Date.now()}-${crypto.randomBytes(6).toString('hex')}.${IMAGE_TYPES[match[1]]}`;
  fs.writeFileSync(path.join(UPLOAD_DIR, name), buf);
  res.status(201).json({ url: `/uploads/${name}` });
});

// QR code for any link, for badges and flyers: ?data=<url>&format=png|svg&size=<px>&color=<hex>
admin.get('/qr', async (req, res) => {
  const data = str(req.query.data, 1000);
  if (!data) return res.status(400).json({ error: 'Missing link' });
  const color = /^#[0-9a-f]{6}$/i.test(req.query.color || '') ? req.query.color : '#0b1f3a';
  const opts = { errorCorrectionLevel: 'M', margin: 2, color: { dark: color, light: '#ffffff' } };
  try {
    if (req.query.format === 'svg') {
      res.type('image/svg+xml').send(await QRCode.toString(data, { ...opts, type: 'svg' }));
    } else {
      const width = Math.min(4000, Math.max(200, Number(req.query.size) || 1200));
      res.type('image/png').send(await QRCode.toBuffer(data, { ...opts, width }));
    }
  } catch (e) {
    res.status(400).json({ error: 'Could not create a QR code for that link' });
  }
});

admin.post('/account', (req, res) => {
  const { currentPassword, newUsername, newPassword } = req.body || {};
  if (!verifyPassword(String(currentPassword || ''), db.admin.passwordHash)) {
    return res.status(400).json({ error: 'Current password is incorrect' });
  }
  if (newPassword !== undefined && newPassword !== '') {
    if (String(newPassword).length < 8) return res.status(400).json({ error: 'New password must be at least 8 characters' });
    db.admin.passwordHash = hashPassword(String(newPassword));
    db.admin.isDefault = false;
  }
  if (newUsername) db.admin.username = str(newUsername, 60);
  commit();
  setSessionCookie(req, res, makeToken(db.admin.username), SESSION_TTL_MS);
  res.json({ ok: true, username: db.admin.username });
});

// Backup / restore of all public content
admin.get('/export', (req, res) => {
  res.setHeader('Content-Disposition', 'attachment; filename="abcdrybasin-backup.json"');
  res.json(publicContent());
});
admin.post('/import', (req, res) => {
  const b = req.body || {};
  if (!b.event || !Array.isArray(b.features) || !Array.isArray(b.days) || !Array.isArray(b.partners)) {
    return res.status(400).json({ error: 'Invalid backup file' });
  }
  const event = {};
  for (const key of EVENT_FIELDS) event[key] = str(b.event[key], 1000);
  event.showQr = bool(b.event.showQr);
  db.event = event;
  db.features = b.features.map((f) => ({ id: newId('f'), ...cleanFeature(f) }));
  db.partners = b.partners.map((p) => ({ id: newId('p'), ...cleanPartner(p) }));
  db.days = b.days.map((d) => ({
    id: newId('d'), ...cleanDay(d),
    sessions: (Array.isArray(d.sessions) ? d.sessions : []).map((s) => ({ id: newId('s'), ...cleanSession(s) }))
  }));
  commit();
  res.json(publicContent());
});
admin.post('/reset', (req, res) => {
  const seed = JSON.parse(fs.readFileSync(SEED_FILE, 'utf8'));
  Object.assign(db, { event: seed.event, features: seed.features, days: seed.days, partners: seed.partners });
  commit();
  res.json(publicContent());
});

// 3D farm layout
function cleanFarmLayout(b) {
  if (!b || !Array.isArray(b.objects) || b.objects.length > 20000) return null;
  const num = (v, min, max, def = 0) => {
    const n = Number(v);
    return Number.isFinite(n) ? Math.min(max, Math.max(min, n)) : def;
  };
  const objects = b.objects
    .filter((o) => o && typeof o.asset === 'string' && /^[a-z0-9_]{1,64}$/.test(o.asset))
    .map((o) => ({
      asset: o.asset,
      x: num(o.x, -1000, 1000), z: num(o.z, -1000, 1000), ry: num(o.ry, -720, 720),
      sx: num(o.sx, 0.05, 50, 1), sy: num(o.sy, 0.05, 50, 1), sz: num(o.sz, 0.05, 50, 1)
    }));
  let ground = null;
  if (b.ground && typeof b.ground === 'object' && typeof b.ground.data === 'string' && b.ground.data.length < 8_000_000 &&
      /^[A-Za-z0-9+/=]*$/.test(b.ground.data)) {
    ground = { size: num(b.ground.size, 16, 2048, 512), extent: num(b.ground.extent, 10, 2000, 140), data: b.ground.data };
  }
  const zones = (Array.isArray(b.zones) ? b.zones : []).slice(0, 60).filter((z) => z && typeof z === 'object').map((z) => {
    const view = Array.isArray(z.view) && z.view.length === 6 && z.view.every((v) => Number.isFinite(Number(v)))
      ? z.view.map((v) => num(v, -2000, 2000)) : undefined;
    return { name: str(z.name, 60) || 'Zone', icon: str(z.icon, 8), x: num(z.x, -1000, 1000), z: num(z.z, -1000, 1000),
      h: num(z.h, 1, 100, 9), area: num(z.area, 0, 1e7), notes: str(z.notes, 300), view };
  });
  return { version: 1, savedAt: new Date().toISOString(), objects, ground, zones };
}
admin.put('/farm', (req, res) => {
  const layout = cleanFarmLayout(req.body);
  if (!layout) return res.status(400).json({ error: 'Invalid farm layout' });
  const tmp = `${FARM_FILE}.${process.pid}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(layout));
  fs.renameSync(tmp, FARM_FILE);
  res.json({ ok: true, savedAt: layout.savedAt, objects: layout.objects.length });
});
admin.put('/farm/dashboard', (req, res) => {
  const d = cleanDashboard(req.body);
  if (!d) return res.status(400).json({ error: 'Invalid dashboard' });
  writeDashboard(d);
  res.json(d);
});
admin.delete('/farm/dashboard', (req, res) => {
  fs.rmSync(DASHBOARD_FILE, { force: true });
  res.json({ ok: true });
});
admin.delete('/farm', (req, res) => {
  if (fs.existsSync(FARM_FILE)) fs.unlinkSync(FARM_FILE);
  res.json({ ok: true });
});

// Upload a .glb model: body = the binary file, metadata in the query string.
// `replaces` = id of a built-in asset to swap out (existing layouts then use the new model).
admin.post('/farm/models', express.raw({ type: () => true, limit: '80mb' }), (req, res) => {
  const buf = req.body;
  if (!Buffer.isBuffer(buf) || buf.length < 20 || buf.toString('ascii', 0, 4) !== 'glTF') {
    return res.status(400).json({ error: 'Please upload a binary glTF file (.glb)' });
  }
  const q = req.query;
  const label = str(q.label, 80) || 'Custom model';
  const category = str(q.category, 40) || 'My models';
  const replaces = /^[a-z0-9_]{1,64}$/.test(q.replaces || '') ? q.replaces : '';
  const slug = label.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '').slice(0, 40) || 'model';
  const id = replaces || `${slug}_${crypto.randomBytes(3).toString('hex')}`;
  const file = `${id}-${crypto.randomBytes(4).toString('hex')}.glb`;
  fs.writeFileSync(path.join(MODELS_DIR, file), buf);
  const num = (v, def) => (Number.isFinite(Number(v)) && Number(v) > 0 ? Math.min(Number(v), 1000) : def);
  const list = readModels();
  const old = list.find((m) => m.id === id);
  if (old) fs.rmSync(path.join(MODELS_DIR, old.file), { force: true });
  const entry = { id, label, category, file, scale: num(q.scale, 1), clearGrass: q.clearGrass !== '0', replaces: replaces || undefined,
    uploadedAt: new Date().toISOString() };
  writeModels([...list.filter((m) => m.id !== id), entry]);
  res.json(entry);
});
admin.put('/farm/models/:id', (req, res) => {
  const list = readModels();
  const m = list.find((x) => x.id === req.params.id);
  if (!m) return res.status(404).json({ error: 'Not found' });
  if (req.body.label !== undefined) m.label = str(req.body.label, 80) || m.label;
  if (req.body.category !== undefined) m.category = str(req.body.category, 40) || m.category;
  if (Number(req.body.scale) > 0) m.scale = Math.min(Number(req.body.scale), 1000);
  if (req.body.clearGrass !== undefined) m.clearGrass = bool(req.body.clearGrass);
  writeModels(list);
  res.json(m);
});
admin.delete('/farm/models/:id', (req, res) => {
  const list = readModels();
  const m = list.find((x) => x.id === req.params.id);
  if (!m) return res.status(404).json({ error: 'Not found' });
  fs.rmSync(path.join(MODELS_DIR, m.file), { force: true });
  writeModels(list.filter((x) => x !== m));
  res.json({ ok: true });
});

app.use('/api/admin', admin);
app.use('/api', (req, res) => res.status(404).json({ error: 'Not found' }));

// Static files
app.use('/uploads', express.static(UPLOAD_DIR, { maxAge: '7d' }));
app.use('/farm-models', express.static(MODELS_DIR, { maxAge: '30d', immutable: true })); // file names change on every upload
// three.js for the 3D farm page (/farm), served from node_modules — no CDN needed
app.use('/vendor/three', express.static(path.join(__dirname, 'node_modules', 'three'), { maxAge: '7d' }));
app.get('/admin', (req, res) => res.sendFile(path.join(__dirname, 'public', 'admin.html')));
app.use(express.static(path.join(__dirname, 'public'), { extensions: ['html'] }));

app.use((err, req, res, next) => {
  if (err.type === 'entity.too.large') return res.status(413).json({ error: 'Upload too large' });
  if (err.type === 'entity.parse.failed') return res.status(400).json({ error: 'Invalid JSON' });
  console.error(err);
  res.status(500).json({ error: 'Server error' });
});

app.listen(PORT, HOST, (err) => {
  // Express 5 passes listen errors (e.g. port already in use) here instead of throwing
  if (err) {
    console.error(err.code === 'EADDRINUSE'
      ? `Port ${PORT} is already in use by another program. Pick another port, e.g. set PORT=3001.`
      : `Could not start the server: ${err.message}`);
    process.exit(1);
  }
  console.log(`ABCDryBASIN events site running on http://localhost:${PORT}`);
  console.log(`Admin panel: http://localhost:${PORT}/admin`);
  if (db.admin.isDefault) console.log('Default admin login: admin / admin123 (change it in Admin > Account)');
});
