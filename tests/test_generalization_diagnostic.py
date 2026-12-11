import pytest
import torch

from scripts.diagnose_generalization import restore_logits, scale_stress_view, zoom_out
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


def test_native_and_padded_stress_use_identical_rgb_and_restore_coordinates():
    image = torch.arange(2*3*12*16).float().reshape(2, 3, 12, 16)
    original = image.clone()
    padded, box = scale_stress_view(image, 'zoom_out_half')
    native, native_box = scale_stress_view(image, 'native_half')
    top, left, height, width = box
    assert native.shape == (2, 3, 6, 8)
    assert native_box == (0, 0, height, width)
    assert torch.equal(native, padded[..., top:top+height, left:left+width])
    # A pointwise model has no context dependency: both paths must agree exactly.
    padded_logits = torch.cat((padded, padded[:, :1]), dim=1)
    native_logits = torch.cat((native, native[:, :1]), dim=1)
    assert torch.equal(restore_logits(padded_logits, box, image.shape[-2:]),
                       restore_logits(native_logits, native_box, image.shape[-2:]))
    assert torch.equal(image, original)


def test_scale_stress_default_is_exact_legacy_view_and_unknown_mode_rejected():
    image = torch.randn(1, 3, 10, 14)
    old, old_box = zoom_out(image)
    new, new_box = scale_stress_view(image, 'zoom_out_half')
    assert torch.equal(old, new) and old_box == new_box
    with pytest.raises(ValueError, match='Unknown'):
        scale_stress_view(image, 'unregistered')
