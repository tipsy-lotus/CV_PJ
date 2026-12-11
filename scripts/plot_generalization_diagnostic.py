"""Render recorded frozen-model diagnostics; never evaluates or trains a model."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    record = json.loads(args.input.read_text(encoding='utf-8'))
    if not record.get('complete'):
        raise ValueError('Refuse to plot an incomplete diagnostic as final results')
    names = list(record['results'])
    conditions = record['conditions']
    values = np.array([[record['results'][n]['conditions'][c]['mean_dice'] for c in conditions] for n in names])
    fig, ax = plt.subplots(figsize=(10, 4.1))
    heat = ax.imshow(values, vmin=0.60, vmax=1.0, cmap='YlGnBu', aspect='auto')
    ax.set_xticks(range(len(conditions)), ['Clean', 'Brightness', 'Contrast', 'Color', 'Blur', 'Noise', 'Half-size*'])
    ax.set_yticks(range(len(names)), ['Historical baseline', 'Local baseline', 'C3 resampling', 'C1b weighted CE', 'C5 stronger crop'])
    for row in range(len(names)):
        for col in range(len(conditions)):
            ax.text(col, row, f'{values[row, col]:.3f}', ha='center', va='center',
                    color='white' if values[row, col] > 0.86 else 'black', fontsize=10)
    fig.colorbar(heat, ax=ax, label='Macro Global Dice')
    ax.set_title(f'Frozen models on the same {record["count"]} source-validation images')
    fig.text(.02, .02, '*Whole-image shrinking + interpolation + mean-color padding; not a real-domain or small-region score.', fontsize=8)
    fig.tight_layout(rect=(0, .045, 1, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    if args.output.suffix.lower() == '.svg':
        # Matplotlib emits trailing spaces in path data; normalize for Git checks.
        lines = args.output.read_text(encoding='utf-8').splitlines()
        with args.output.open('w', encoding='utf-8', newline='\n') as stream:
            stream.write('\n'.join(line.rstrip() for line in lines) + '\n')
    plt.close(fig)


if __name__ == '__main__':
    main()
