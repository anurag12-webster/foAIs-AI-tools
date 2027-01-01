import { readFileSync, writeFileSync } from 'node:fs';

const categories = ['Writing', 'Chat', 'Design', 'Video', 'Productivity', 'Audio', 'Developer Tools'];
const platforms = ['Web', 'macOS', 'Windows', 'Linux', 'iOS', 'Android'];
const file = process.env.CATALOG_FILE || 'catalog/community.json';
const { issue } = JSON.parse(readFileSync(process.env.GITHUB_EVENT_PATH, 'utf8'));

const fail = message => { console.error(message); process.exit(1); };
const sections = new Map();
for (const part of `\n${(issue.body || '').replace(/\r/g, '')}`.split(/\n### /).slice(1)) {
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
for (const key of ['download', 'code']) if (!entry[key]) delete entry[key];

const id = app => `${app.name.toLowerCase().replace(/[^a-z0-9]/g, '')}:${new URL(app.website).hostname.replace(/^www\./, '')}`;
if (id(entry).startsWith(':')) fail('The name needs at least one letter or number from A to Z or 0 to 9.');
const apps = JSON.parse(readFileSync(file, 'utf8'));
writeFileSync(file, `${JSON.stringify([entry, ...apps.filter(app => id(app) !== id(entry))], null, 2)}\n`);
console.log(`Published ${entry.name}.`);
