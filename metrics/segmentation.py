import torch
import torch.nn.functional as F

from constants import CLASSES, IGNORE_INDEX


def boundaries(one_hot, valid):
    edges = torch.zeros_like(one_hot)
    horizontal = (one_hot[..., 1:] != one_hot[..., :-1]) & valid[..., 1:] & valid[..., :-1]
    vertical = (one_hot[..., 1:, :] != one_hot[..., :-1, :]) & valid[..., 1:, :] & valid[..., :-1, :]
    edges[..., 1:] |= horizontal & one_hot[..., 1:]
    edges[..., :-1] |= horizontal & one_hot[..., :-1]
    edges[..., 1:, :] |= vertical & one_hot[..., 1:, :]
    edges[..., :-1, :] |= vertical & one_hot[..., :-1, :]
    return edges


def class_scores(values, defined):
    return {name: score if exists else None for name, score, exists in
            zip(CLASSES, values.tolist(), defined.tolist())}


class SegmentationMetrics:
    def __init__(self, device, boundary_radius=None):
        self.confusion = torch.zeros((len(CLASSES), len(CLASSES)), dtype=torch.long, device=device)
        self.boundary_counts = torch.zeros((4, len(CLASSES)), dtype=torch.long, device=device)
        self.radius = boundary_radius

    def update(self, prediction, target):
        valid = target != IGNORE_INDEX
        indices = target[valid] * len(CLASSES) + prediction[valid]
        self.confusion += torch.bincount(indices, minlength=self.confusion.numel()).view_as(self.confusion)
        if self.radius is None:
            return
        class_ids = torch.arange(len(CLASSES), device=target.device).view(1, -1, 1, 1)
        valid = valid.unsqueeze(1)
        pred_edges = boundaries(prediction.unsqueeze(1) == class_ids, valid)
        true_edges = boundaries(target.unsqueeze(1) == class_ids, valid)
        kernel = 2 * self.radius + 1
        pred_near = F.max_pool2d(pred_edges.float(), kernel, stride=1, padding=self.radius).bool()
        true_near = F.max_pool2d(true_edges.float(), kernel, stride=1, padding=self.radius).bool()
        dims = (0, 2, 3)
        self.boundary_counts += torch.stack([
            pred_edges.sum(dims), true_edges.sum(dims),
            (pred_edges & true_near).sum(dims), (true_edges & pred_near).sum(dims),
        ])

    def compute(self):
        matrix = self.confusion.cpu().double()
        if matrix.sum() == 0:
            raise ValueError("Evaluation contains no labeled pixels")
        tp = matrix.diag()
        total = matrix.sum(0) + matrix.sum(1)
        union = total - tp
        present = union > 0
        iou = tp / union.clamp_min(1)
        dice = 2 * tp / total.clamp_min(1)
        result = {
            "miou": iou[present].mean().item(),
            "mean_dice": dice[present].mean().item(),
            "pixel_accuracy": (tp.sum() / matrix.sum()).item(),
            "class_iou": class_scores(iou, present),
            "class_dice": class_scores(dice, present),
        }
        if self.radius is not None:
            pred, true, matched_pred, matched_true = self.boundary_counts.cpu().double()
            has_boundary = (pred + true) > 0
            precision = matched_pred / pred.clamp_min(1)
            recall = matched_true / true.clamp_min(1)
            f1 = (2 * precision * recall) / (precision + recall).clamp_min(1e-12)
            result["boundary_f1"] = f1[has_boundary].mean().item() if has_boundary.any() else None
            result["class_boundary_f1"] = class_scores(f1, has_boundary)
        return result
