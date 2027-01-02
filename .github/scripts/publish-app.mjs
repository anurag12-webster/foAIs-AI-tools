import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';

const categories = ['Writing', 'Chat', 'Design', 'Video', 'Productivity', 'Audio', 'Developer Tools'];
const platforms = ['Web', 'macOS', 'Windows', 'Linux', 'iOS', 'Android'];
const file = process.env.CATALOG_FILE || 'catalog/community.json';
const { issue } = JSON.parse(readFileSync(process.env.GITHUB_EVENT_PATH, 'utf8'));

const fail = message => {
  console.error(message);
  if (process.env.REASON_FILE) writeFileSync(process.env.REASON_FILE, message.replaceAll('@', ''));
  process.exit(1);
};

// Images dropped into a GitHub issue, wherever they landed. They are taken out before the text is read.
const maxImages = 6;
const maxBytes = 5 * 1024 * 1024;
const attachment = /^https:\/\/github\.com\/user-attachments\/assets\/[0-9a-f-]{36}$/i;
const images = [];
const body = (issue.body || '').replace(/\r/g, '')
  .replace(/!\[[^\]]*\]\(\s*([^\s)]+)[^)]*\)|<img\b[^>]*?\bsrc=["']([^"']+)["'][^>]*>/gi, (_, markdown, html) => { images.push(markdown || html); return ''; });
const shots = [...new Set(images)];
if (shots.length > maxImages) fail(`There are ${shots.length} screenshots. The most you can add is ${maxImages}.`);
if (shots.some(url => !attachment.test(url))) fail('Screenshots need to be dragged into the issue, not linked from another site.');

function readImage(data) {
  if (data.length > 24 && data.readUInt32BE(0) === 0x89504e47 && data.toString('latin1', 12, 16) === 'IHDR') return { type: 'png', width: data.readUInt32BE(16), height: data.readUInt32BE(20) };
  if (data.length > 4 && data.readUInt16BE(0) === 0xffd8) {
    for (let at = 2; at + 9 < data.length && data[at] === 0xff;) {
      const marker = data[at + 1];
      if (marker === 0xff) { at++; continue; }
      if (marker >= 0xc0 && marker <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(marker)) return { type: 'jpg', width: data.readUInt16BE(at + 7), height: data.readUInt16BE(at + 5) };
      at += 2 + data.readUInt16BE(at + 2);
    }
  }
  if (data.length > 30 && data.toString('latin1', 0, 4) === 'RIFF' && data.toString('latin1', 8, 12) === 'WEBP') {
    const kind = data.toString('latin1', 12, 16);
    if (kind === 'VP8X') return { type: 'webp', width: data.readUIntLE(24, 3) + 1, height: data.readUIntLE(27, 3) + 1 };
    if (kind === 'VP8 ') return { type: 'webp', width: data.readUInt16LE(26) & 0x3fff, height: data.readUInt16LE(28) & 0x3fff };
    if (kind === 'VP8L') { const bits = data.readUInt32LE(21); return { type: 'webp', width: (bits & 0x3fff) + 1, height: ((bits >>> 14) & 0x3fff) + 1 }; }
  }
  return null;
}

async function download(url, number) {
  let data;
  try {
    const response = await fetch(url.replace('https://github.com', process.env.ATTACHMENT_ORIGIN || 'https://github.com'), { signal: AbortSignal.timeout(30000) });
    if (!response.ok) throw new Error(`status ${response.status}`);
    data = Buffer.from(await response.arrayBuffer());
  } catch { fail(`Screenshot ${number} could not be downloaded. Try attaching it again.`); }
  if (data.length > maxBytes) fail(`Screenshot ${number} is larger than 5 MB.`);
  const image = readImage(data);
  if (!image) fail(`Screenshot ${number} is not a PNG, JPG or WebP image.`);
  if (Math.min(image.width, image.height) < 200 || Math.max(image.width, image.height) > 8000) fail(`Screenshot ${number} is ${image.width} by ${image.height} pixels. Each side needs to be between 200 and 8000.`);
  return { ...image, data };
}

const sections = new Map();
for (const part of `\n${body}`.split(/\n### /).slice(1)) {
  const [heading, ...lines] = part.split('\n');
  const key = heading.trim();
  if (sections.has(key)) fail(`The section "${key}" appears twice.`);
  const value = lines.join(' ').replace(/\s+/g, ' ').trim();
  sections.set(key, value === '_None_' ? '' : value);
}

function text(key, max, required = true) {
  const value = sections.get(key) || '';
  if (required && !value) fail(`"${key}" is empty.`);
  if (value.length > max) fail(`"${key}" is longer than ${max} characters.`);
  return value;
}
function link(key, required = false) {
  const value = text(key, 500, required);
  if (!value) return '';
  let url;
  try { url = new URL(value); } catch { fail(`"${key}" is not a valid link.`); }
  if (!['https:', 'http:'].includes(url.protocol) || url.username || url.password) fail(`"${key}" must be a plain web link.`);
  return url.href;
}

const entry = {
  name: text('Name', 80), description: text('Description', 320), category: text('Category', 40), website: link('Website', true),
  download: link('Download'), code: link('Source code'),
  platforms: text('Platforms', 200, false).split(',').map(value => value.trim()).filter(value => platforms.includes(value)),
  usage: text('First steps', 420)
};
if (!categories.includes(entry.category)) fail(`"${entry.category}" is not a category.`);
if (entry.download && !entry.download.startsWith('https:')) fail('"Download" needs to start with https://.');
for (const key of ['download', 'code']) if (!entry[key]) delete entry[key];

const id = app => `${app.name.toLowerCase().replace(/[^a-z0-9]/g, '')}:${new URL(app.website).hostname.replace(/^www\./, '')}`;
if (id(entry).startsWith(':')) fail('The name needs at least one letter or number from A to Z or 0 to 9.');
const apps = JSON.parse(readFileSync(file, 'utf8'));

// Copies are saved here so an image cannot change after it was reviewed.
if (shots.length) {
  const saved = await Promise.all(shots.map((url, index) => download(url, index + 1)));
  const folder = `screenshots/${id(entry).replace(/[^a-z0-9]+/g, '-')}`;
  const target = join(dirname(file), folder);
  rmSync(target, { recursive: true, force: true });
  mkdirSync(target, { recursive: true });
  entry.screenshots = saved.map(({ data, type, width, height }) => {
    const name = `${createHash('sha256').update(data).digest('hex').slice(0, 16)}.${type}`;
    writeFileSync(join(target, name), data);
    return { file: `catalog/${folder}/${name}`, width, height };
  });
} else {
  // Updating a listing without attaching images keeps the ones it has.
  const previous = apps.find(app => id(app) === id(entry))?.screenshots;
  if (previous) entry.screenshots = previous;
}
writeFileSync(file, `${JSON.stringify([...apps.filter(app => id(app) !== id(entry)), entry], null, 2)}\n`);
console.log(`Published ${entry.name}.`);
