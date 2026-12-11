import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import zipfile
from run_gpt_sol import image_input, resolve_members

parser = argparse.ArgumentParser(description='Build the 30-photo grading dashboard.')
parser.add_argument('--dataset', type=Path, required=True)
parser.add_argument('--output', type=Path, default=Path('grading_ready.html'))
args = parser.parse_args()
root = Path(__file__).resolve().parent
sources = [
    ('GPT-6 Sol', root / 'results/gpt_sol.jsonl'),
    ('InternVL3-8B', root / 'results/internvl.jsonl'),
    ('Qwen-Drive-1.0-4B', root / 'results/qwen_drive.jsonl'),
]
runs = []
for label, path in sources:
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    indexed = {row['path']: row for row in rows}
    assert len(rows) == len(indexed) == 400
    assert all(row['caption'].strip() and row['error'] is None for row in rows)
    runs.append((label, hashlib.sha256(raw).hexdigest(), indexed))
reference = runs[-1][2]
assert all(set(rows) == set(reference) for _, _, rows in runs)
for path, row in reference.items():
    for _, _, rows in runs:
        assert all(rows[path][key] == row[key] for key in ('image_id', 'source_image_id', 'group', 'batch'))
    assert row['image_id'] == hashlib.sha256(path.encode()).hexdigest()
assert Counter(row['group'] for row in reference.values()) == dict.fromkeys(
    ('pedestrians', 'bad_weather', 'night', 'heavy_traffic', 'clear_day'),80)
rng = random.Random(4705)
selected = []
for group in sorted({row['group'] for row in reference.values()}):
    selected.extend(rng.sample([path for path, row in sorted(reference.items()) if row['group'] == group], 6))
rng.shuffle(selected)
with zipfile.ZipFile(args.dataset) as archive:
    members = resolve_members(archive, list(reference.values()))
    photos = []
    for path in selected:
        mime, data = image_input(archive, members[path])
        photos.append({'id':reference[path]['image_id'], 'path':path,
                       'url':f'data:{mime};base64,' + base64.b64encode(data).decode('ascii')})
payload = {
    'photos': photos,
    'runs': [{'label':label,'key':key,
              'rows':[[reference[path]['image_id'],{'caption':rows[path]['caption']}] for path in selected]}
             for label,key,rows in runs],
}
html = (root / 'grading.html').read_text()
start = html.index('  <details id="setup"')
end = html.index('  <p id="status"',start)
html = html[:start] + html[end:]
html = html.replace('<script>','<script id="grading-data" type="application/json">\n'
                    +json.dumps(payload,ensure_ascii=True).replace('<',r'\u003c')
                    +'\n</script>\n<script>',1)
start = html.index('function parse(')
end = html.index('function totalScore',start)
html = html[:start] + html[end:]
start = html.index("$('load').addEventListener(")
end = html.index('function render()',start)
html = html[:start] + html[end:]
html = html.replace('let session, storageKey, runs, pictures, imageUrl, shownImage, photoReady = false;',
'''let session, storageKey, runs, pictures, photoPaths, shownImage, photoReady = false;''')
html = html.replace("$('image-id').textContent = id;", "$('image-id').textContent = photoPaths.get(id);")
html = html.replace('    if (imageUrl) URL.revokeObjectURL(imageUrl);\n    const url = URL.createObjectURL(image);\n    imageUrl = url;',
                    '    const url = image;')
html = html.replace('imageUrl === url','shownImage === url')
html = html.replace("'Traffic scene ' + id", "'Traffic scene ' + photoPaths.get(id)")
html = html.replace("id + ' · Photo could not be opened'", "photoPaths.get(id) + ' · Photo could not be opened'")
html = html.replace("'image_id', 'model_run'","'image_id', 'image_path', 'model_run'").replace('rows.push([id, label, key,','rows.push([id, photoPaths.get(id), label, key,')
html = html.replace('</script>\n</html>', '''const embedded = JSON.parse($('grading-data').textContent);
runs = embedded.runs.map(run => ({...run, rows: new Map(run.rows)}));
pictures = new Map(embedded.photos.map(({id, url}) => [id, url]));
photoPaths = new Map(embedded.photos.map(({id, path}) => [id, path]));
const ids = [...pictures.keys()];
storageKey = 'traffic-grading-30:' + [...runs.map(run => run.key), ...ids].join(':');
try { session = JSON.parse(localStorage.getItem(storageKey) || 'null'); }
catch { session = null; }
session ??= {ids, grades: {}, position: 0, run: 0};
$('position').replaceChildren(...ids.map((id, i) => new Option((i + 1) + ' of ' + ids.length, i)));
$('run').replaceChildren(...runs.map((run, i) => new Option(run.label, i)));
$('status').textContent = '30 shared photos · 6 per traffic category · 90 captions';
$('workspace').hidden = $('results').hidden = false;
save();
render();
</script>
</html>''')
out = args.output
out.write_text(html,encoding='utf-8')
print(out.resolve(), out.stat().st_size, 'bytes')
print(Counter(reference[path]['group'] for path in selected))
