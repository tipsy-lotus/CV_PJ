"""Read-only legacy parity audit: real data batches and mock CPU gradients, no training run."""
import argparse
import ast
import copy
import hashlib
import importlib
import itertools
import json
from pathlib import Path
import sys
import zipfile

import torch


def function_tree(source, name):
    return next(node for node in ast.walk(ast.parse(source))
                if isinstance(node, ast.FunctionDef) and node.name == name)


class RemoveBoundaryBranch(ast.NodeTransformer):
    def visit_If(self, node):
        node = self.generic_visit(node)
        if (isinstance(node.test, ast.Call) and isinstance(node.test.func, ast.Name)
                and node.test.func.id == 'isinstance' and len(node.test.args) == 2
                and isinstance(node.test.args[1], ast.Name) and node.test.args[1].id == 'dict'):
            return node.orelse
        return node


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy-zip', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Refuse to overwrite an existing audit')
    torch.set_num_threads(2)
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))
    # ZIP import keeps the user's original source archive untouched.
    sys.path.insert(0, args.legacy_zip.resolve().as_posix() + '/pj')
    legacy_data = importlib.import_module('groundcover.data')
    legacy_runtime = importlib.import_module('groundcover.runtime')
    legacy_models = importlib.import_module('groundcover.models')
    legacy_train = importlib.import_module('train')
    from datasets import data as current_data
    from experiments import runtime, train
    from losses.segmentation import segmentation_loss
    from models.unet import build_model
    config = runtime.read_config(repo / 'configs/baseline.yaml')
    assert not any(config['modules'].values()) and config['loss']['class_weights'] is None
    with zipfile.ZipFile(args.legacy_zip) as package:
        sources = {name: package.read(name).decode('utf-8') for name in (
            'pj/train.py', 'pj/groundcover/data.py', 'pj/groundcover/runtime.py',
            'pj/groundcover/models.py', 'pj/groundcover/metrics.py')}
    old_epoch = function_tree(sources['pj/train.py'], 'train_epoch')
    new_epoch = RemoveBoundaryBranch().visit(copy.deepcopy(function_tree(
        (repo / 'experiments/train.py').read_text(), 'train_epoch')))
    static = dict(
        unet_train_epoch_ast_equal=ast.dump(old_epoch) == ast.dump(new_epoch),
        augmentation_ast_equal=ast.dump(function_tree(sources['pj/groundcover/data.py'], 'augment'))
        == ast.dump(function_tree((repo / 'datasets/data.py').read_text(), 'augment')),
        learning_rate_max_difference=max(abs(legacy_train.learning_rate(i, config['training'])
                                             - train.learning_rate(i, config['training'])) for i in range(1, 41)),
    )
    # Two batches of existing training data; no forward or weight update on these images.
    old_pairs = legacy_data.read_pairs(args.data_root)['train'][:16]
    new_pairs = current_data.read_pairs(args.data_root)['train'][:16]
    old_set = legacy_data.SyntheWorld(old_pairs, 512, crop_min_scale=.8)
    new_set = current_data.SyntheWorld(new_pairs, 512, crop_min_scale=.8)
    legacy_runtime.seed_everything(43)
    old_batches = list(itertools.islice(legacy_runtime.make_loader(old_set, config, torch.device('cpu'), train_seed=43), 2))
    runtime.seed_everything(43)
    new_batches = list(itertools.islice(runtime.make_loader(new_set, config, torch.device('cpu'), train_seed=43), 2))
    batch_equal = [dict(images=torch.equal(a[0], b[0]), labels=torch.equal(a[1], b[1]))
                   for a, b in zip(old_batches, new_batches)]
    assert len(batch_equal) == 2
    del old_batches, new_batches
    legacy_runtime.seed_everything(42)
    old_model = legacy_models.build_model(config)
    runtime.seed_everything(42)
    new_model = build_model(config)
    old_state, new_state = old_model.state_dict(), new_model.state_dict()
    initial_equal = old_state.keys() == new_state.keys() and all(torch.equal(v, new_state[k]) for k, v in old_state.items())
    runtime.seed_everything(100)
    images = torch.rand(2, 3, 64, 64)
    labels = torch.randint(0, 4, (2, 64, 64)); labels[:, :2, :] = 255
    legacy_runtime.seed_everything(43)
    old_logits = old_model(images)
    old_loss = legacy_runtime.segmentation_loss(old_logits, labels, config['loss']); old_loss.backward()
    runtime.seed_everything(43)
    new_logits = new_model(images)
    new_loss = segmentation_loss(new_logits, labels, config['loss']); new_loss.backward()
    old_parameters, new_parameters = dict(old_model.named_parameters()), dict(new_model.named_parameters())
    gradient_equal = all((p.grad is None and new_parameters[name].grad is None) or
                         (p.grad is not None and new_parameters[name].grad is not None
                          and torch.equal(p.grad, new_parameters[name].grad)) for name, p in old_parameters.items())
    report = dict(purpose='engineering parity only; no optimizer step, no baseline experiment or score',
                  device='cpu', torch_version=str(torch.__version__),
                  legacy_archive_sha256=hashlib.sha256(args.legacy_zip.read_bytes()).hexdigest(),
                  source_sha256={k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()},
                  static=static, real_training_batches=2, batch_size=8, workers=config['training']['workers'],
                  batch_exact_equality=batch_equal, initialization_exact_equality=initial_equal,
                  mock_train_logits_max_difference=float((old_logits-new_logits).abs().max().detach()),
                  mock_loss_absolute_difference=float((old_loss-new_loss).abs().detach()),
                  mock_gradients_exact_equality=gradient_equal,
                  limitation='Same-environment check of supplied ZIP; does not establish old run Git identity or cross-hardware trajectories')
    passed = (all(static[k] for k in ('unet_train_epoch_ast_equal', 'augmentation_ast_equal'))
              and static['learning_rate_max_difference'] == 0
              and all(x['images'] and x['labels'] for x in batch_equal) and initial_equal
              and report['mock_train_logits_max_difference'] == 0
              and report['mock_loss_absolute_difference'] == 0 and gradient_equal)
    report['passed'] = passed
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)
    if not passed:
        raise SystemExit('Parity mismatch: inspect before any new experiment')


if __name__ == '__main__':
    main()
