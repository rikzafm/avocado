"""Build a reversible test subset and rescore the frozen app and V3 exports."""
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from common import DATA, LABELS, ROOT
from check_test import DIR, RUN, inspect, read, audit, held, kept, family_key
from evaluate import digest, lite, views

DEST = ROOT / 'dataset/indonesia_test_clean_v3'
OUT = RUN / 'test_clean'


def write_csv(path, records):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def prepare():
    inspect()
    original = read(DATA / 'test/_classes.csv')
    flags = read(DIR / 'photos.csv')
    train_groups = {audit[i]['group'] for i in kept}
    assert len(flags) == len(original) == len(held)
    dest = DEST / 'test'
    dest.mkdir(parents=True, exist_ok=True)
    info = []
    for i, row, flag in zip(held, original, flags):
        name = row['filename']
        assert flag['filename'] == name and flag['label'] == audit[i]['label']
        reasons = [key for key in ('other_test_label', 'mixed_angle_labels',
                                   'other_training_label') if int(flag[key])]
        assert bool(reasons) == bool(int(flag['review']))
        shared = audit[i]['group'] in train_groups
        assert shared == bool(int(flag['shared_group']))
        if not reasons:
            target = dest / name
            if not target.exists():
                shutil.copyfile(DATA / 'test' / name, target)
            assert digest(target) == audit[i]['sha256']
        info.append(dict(number=flag['number'], filename=name, label=flag['label'],
                         retained=int(not reasons), reasons='|'.join(reasons),
                         group=audit[i]['group'], shared_v3_group=int(shared),
                         sha256=audit[i]['sha256']))
    selected = [r for r, m in zip(original, info) if m['retained']]
    assert {r['filename'] for r in selected} == {p.name for p in dest.glob('*.jpg')}
    write_csv(dest / '_classes.csv', selected)

    # Sensitivity check: collapse repeated angles and strong within-test matches.
    # Choose the first CSV row per component without consulting model outputs.
    ids = {r['filename']: i for i, r in enumerate(info) if r['retained']}
    component = np.arange(len(info))

    def join(i, j):
        assert info[i]['label'] == info[j]['label']
        component[component == max(component[i], component[j])] = min(component[i], component[j])

    angles = {}
    for name, i in ids.items():
        if name.startswith('P'):
            join(i, angles.setdefault(family_key(name), i))
    for pair in read(DIR / 'strong_pairs.csv'):
        a, b = pair['test_file'], pair['other_file']
        if pair['other_set'] == 'test' and a in ids and b in ids:
            join(ids[a], ids[b])
    for i, r in enumerate(info):
        r['representative_number'] = info[component[i]]['number'] if r['retained'] else ''
    write_csv(DEST / 'manifest.csv', info)
    write_csv(DEST / 'review.csv', [r for r in info if not r['retained']])
    write_csv(DEST / 'representatives.csv', [r for r, m in zip(original, info)
                                           if m['number'] == m['representative_number']])
    write_csv(DEST / 'no_v3_group_overlap.csv', [r for r, m in zip(original, info)
                                               if m['retained'] and not m['shared_v3_group']])
    return info


def metrics(records, key):
    cm = np.zeros((3, 3), dtype=int)
    for r in records:
        cm[LABELS.index(r['label']), LABELS.index(r[key])] += 1
    correct = int(cm.trace())
    f1 = 2 * cm.diagonal() / (cm.sum(0) + cm.sum(1)) if np.all(cm.sum(1)) else None
    return dict(correct=correct, accuracy=correct / len(records), matrix=cm.tolist(),
                macro_f1=float(f1.mean()) if f1 is not None else None)


def evaluate(info):
    OUT.mkdir(exist_ok=True)
    reference = json.loads((RUN / 'benchmark.json').read_text())
    paths = {'app': ROOT / 'model/avocado_indonesia_fp16.tflite',
             'clean': RUN / 'clean_fp16.tflite'}
    images = np.stack([views((DEST if r['retained'] else DATA) / 'test' / r['filename'])[:3]
                       for r in info]).reshape(-1, 224, 224, 3).astype('f')
    for name, path in paths.items():
        assert digest(path) == reference[name]['sha256']
        n = reference[name]['views']
        probs = lite(path, images)[0][:, :n].mean(1)
        for r, p in zip(info, probs):
            r[name] = LABELS[p.argmax()]
            r[name + '_confidence'] = float(p.max())
    saved = {r['filename']: r for r in read(RUN / 'benchmark.csv')}
    assert all(saved[r['filename']][k] == r[k] for r in info for k in paths)
    filtered = [r for r in info if r['retained']]
    parts = dict(original=info, filtered=filtered,
                 representatives=[r for r in filtered if r['number'] == r['representative_number']],
                 no_v3_group_overlap=[r for r in filtered if not r['shared_v3_group']],
                 review=[r for r in info if not r['retained']])
    results = {}
    for key, part in parts.items():
        results[key] = dict(n=len(part), counts=dict(Counter(r['label'] for r in part)),
                            groups=len({r['group'] for r in part}),
                            shared_v3_group=sum(r['shared_v3_group'] for r in part),
                            app=metrics(part,'app'), v3=metrics(part,'clean'))
        print(key, results[key])
    write_csv(OUT / 'predictions.csv', filtered)
    write_csv(OUT / 'all_predictions.csv', info)
    (OUT / 'metrics.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    evaluate(prepare())
