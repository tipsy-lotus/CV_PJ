import torch


def fourier_style_mix(images, probability=0.5, max_weight=0.3):
    """Mix full RGB amplitudes within a training batch, retaining source phase."""
    n = len(images)
    if n < 2 or max_weight == 0 or torch.rand(()) >= probability:
        return images

    # A random cycle gives every image a different donor, even at batch size 2.
    order = torch.randperm(n, device=images.device)
    donors = torch.empty_like(order)
    donors[order] = order.roll(1)
    weight = torch.rand(n, 1, 1, 1, device=images.device) * max_weight
    spectrum = torch.fft.rfft2(images.float())
    amplitude = spectrum.abs()
    mixed = torch.lerp(amplitude, amplitude[donors], weight)
    result = torch.fft.irfft2(torch.polar(mixed, spectrum.angle()), s=images.shape[-2:])
    return result.clamp_(0, 1).to(images.dtype)
