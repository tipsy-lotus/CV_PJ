"""Reproduce source-validation figures from archived metrics; no GPU/data access."""
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
cache = REPO / 'logs/c7_plot_cache'
cache.mkdir(parents=True, exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(cache)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def curve(path):
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 40
    return [int(row['epoch']) for row in rows], [float(row['mean_dice']) for row in rows]


def main():
    baseline = read(ROOT / 'baseline_frozen_evaluation.json')['clean']
    c7 = read(ROOT / 'evaluation_verified.json')['clean']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    colors = ('#415A77', '#C65D21')
    for path, label, color in (
        (ROOT.parent/'local_baseline_20261211/metrics.csv', 'Existing local baseline', colors[0]),
        (ROOT/'metrics.csv', 'C7 shrink-view augmentation', colors[1]),
    ):
        x, y = curve(path)
        axes[0].plot(x, y, label=label, color=color, linewidth=1.8)
    axes[0].set(xlabel='Epoch', ylabel='Macro Global Dice', xlim=(1, 40), ylim=(0, 1),
                title='Full 40-epoch source-validation trajectory')
    axes[0].grid(alpha=.2)
    axes[0].legend(fontsize=8, loc='lower right')
    names = ('buildings', 'water', 'trees')
    for offset, source, label, color in (
        (-.18, baseline, 'Existing local baseline', colors[0]),
        (.18, c7, 'C7', colors[1]),
    ):
        values = [source['region_metrics'][name]['small']['f1'] for name in names]
        bars = axes[1].bar([i+offset for i in range(3)], values, width=.34, color=color, label=label)
        axes[1].bar_label(bars, labels=[f'{v:.4f}' for v in values], fontsize=8, padding=3)
    axes[1].set(xticks=range(3), xticklabels=[n.title() for n in names], ylabel='Small semantic-region F1',
                ylim=(0, 1), title='Same 6,020 validation images and training thresholds')
    axes[1].legend(fontsize=8, loc='lower right')
    axes[1].grid(axis='y', alpha=.2)
    fig.suptitle('Synthetic validation only; one seed; no Kaggle score inferred', fontsize=11)
    fig.savefig(ROOT/'source_comparison.png', dpi=160)
    fig.savefig(ROOT/'source_comparison.svg', metadata={'Date': None})
    plt.close(fig)


if __name__ == '__main__':
    main()
