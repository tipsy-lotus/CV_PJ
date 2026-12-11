import pytest
import torch

from scripts.diagnose_generalization import restore_logits, zoom_out
from metrics.segmentation import SegmentationMetrics


def test_zoom_keeps_whole_image_and_uses_image_mean_padding():
    image = torch.arange(3*8*8).float().reshape(1, 3, 8, 8)
    canvas, box = zoom_out(image)
    assert box == (2, 2, 4, 4)
    expected = torch.nn.functional.interpolate(image, size=(4, 4), mode='bilinear', align_corners=False)
    torch.testing.assert_close(canvas[..., 2:6, 2:6], expected)
    torch.testing.assert_close(canvas[..., 0, 0], image.mean((-2, -1)))
    assert torch.equal(image, torch.arange(3*8*8).float().reshape_as(image))


def test_identity_geometry_and_full_gt_false_positive_accounting():
    logits = torch.randn(1, 4, 8, 8)
    _, box = zoom_out(torch.zeros(1, 3, 8, 8), 1)
    torch.testing.assert_close(restore_logits(logits, box, (8, 8)), logits)
    truth = torch.tensor([[[0, 1], [255, 1]]])
    prediction = torch.tensor([[[1, 1], [3, 0]]])
    metric = SegmentationMetrics(torch.device('cpu'))
    metric.update(prediction, truth)
    assert metric.confusion.sum(1).tolist() == [1, 2, 0, 0]
    assert metric.confusion[0, 1] == 1  # background false positive retained
    assert metric.compute()['class_dice']['buildings'] == 0.5


def test_zoom_rejects_invalid_scale():
    with pytest.raises(ValueError):
        zoom_out(torch.zeros(1, 3, 8, 8), 0)
