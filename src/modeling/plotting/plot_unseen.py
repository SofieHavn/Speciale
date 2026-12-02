
2
3
4
5
6
7
8
9
10
11
12
13
14
15
16
17
18
19
20
21
22
23
24
25
26
27
28
29
30
31
32
33
34
35
36
37
38
39
40
41
42
43
44
45
46
47
48
49
50
51
52
53
54
55
56
57
58
59
60
61
62
63
64
65
66
67
68
69
70
71
72
73
74
75
76
77
78
79
80
81
82
83
84
85
86
87
88
89
90
91
92
93
94
95
96
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from performance_heatmap import (
    LEVELS, BBOX_COLUMNS, read_species_file, load_cnw_manifest,
    load_ip102_manifest, load_external_predictions, parse_cnw_bboxes,
    dataset_display_name, model_display_name,
)

HIGHER = ('order', 'family', 'genus')
METRICS = ['order_accuracy', 'family_accuracy', 'genus_accuracy', 'fpa3', 'tice']
LABELS = ['Order', 'Family', 'Genus', 'FPA₃', 'TICE']


def evaluate(run_dir, dataset_key, manifest_path, hierarchy_path, tree_path, species):
    predictions = load_external_predictions(run_dir, dataset_key)
    if dataset_key.startswith('cnw_'):
        manifest = load_cnw_manifest(manifest_path, hierarchy_path)
        predictions = parse_cnw_bboxes(predictions)
        keys = ['image_path', *BBOX_COLUMNS]
    elif dataset_key.startswith('ip102_'):
        manifest = load_ip102_manifest(manifest_path, hierarchy_path)
        keys = ['image_path']
    else:
        raise ValueError(f'Unsupported dataset: {dataset_key}')

    n = len(predictions)
    predictions = predictions.merge(manifest, on=keys, how='left',
                                    validate='many_to_one', indicator=True)
    if len(predictions) != n or not predictions['_merge'].eq('both').all():
        raise ValueError('Predictions could not all be matched to the manifest.')
    if predictions[list(HIGHER)].isna().any().any():
        raise ValueError('Missing higher-level taxonomy after manifest join.')
    names = predictions['species'].astype('string').str.strip()
    print(f'{dataset_key}: {n} matched predictions; '
          f'{names.isna().sum()} without species labels.')
    predictions = predictions.loc[names.isin(species)].copy()
    predictions['species'] = names.loc[predictions.index]
    for level in HIGHER:
        truth = predictions[level].astype('string').str.strip()
        if truth.eq('').any():
            raise ValueError(f'Empty {level} label in selected samples.')
        predictions[f'{level}_accuracy'] = truth.eq(
            predictions[f'predicted_{level}'].astype('string').str.strip())
    predictions['fpa3'] = predictions[METRICS[:3]].all(axis=1)

    with tree_path.open(encoding='utf-8') as f:
        tree = json.load(f)
    if not isinstance(tree, list) or not tree or any(
        not isinstance(p, list) or len(p) != len(LEVELS) or
        any(not isinstance(v, int) or v < 0 for v in p) for p in tree
    ):
        raise ValueError(f'Invalid prediction tree: {tree_path}')
    valid = {tuple(p) for p in tree}
    predictions['tice'] = [p not in valid for p in predictions[
        [f'{level}_prediction_id' for level in LEVELS]
    ].itertuples(index=False, name=None)]

    rows = []
    for name in species:
        subset = predictions.loc[predictions['species'].eq(name)]
        rows.append({'class_name': name, 'support': len(subset),
                     **subset[METRICS].mean().to_dict()})
    rows.append({'class_name': 'All selected species', 'support': len(predictions),
                 **predictions[METRICS].mean().to_dict()})
    return pd.DataFrame(rows)


def plot(result, output, title):
    values = result[METRICS].to_numpy(dtype=float)
    # Accuracy: high is good. TICE: low is good. Same color semantics.
    colors = values.copy()
    colors[:, -1] = 1 - colors[:, -1]
    cmap = plt.get_cmap('RdYlGn').copy()
    cmap.set_bad('#dddddd')
    fig, ax = plt.subplots(figsize=(8.8, max(2.8, 1.8 + .55 * len(result))))
    ax.imshow(np.ma.masked_invalid(colors), cmap=cmap, vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(result)), [f'{r.class_name} (n={r.support})' for r in result.itertuples()])
    for i in range(len(result)):
        for j in range(len(LABELS)):
            v = values[i, j]
            ax.text(j, i, f'{v:.1%}' if np.isfinite(v) else '—', ha='center', va='center', color='black')
    ax.set_xticks(np.arange(-.5, len(LABELS), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(result), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.5)
    ax.tick_params(which='both', length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, pad=35)