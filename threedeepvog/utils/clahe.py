"""
Batched CLAHE with the exact output of kornia.enhance.equalize_clahe, ~20-50x faster.

kornia builds every tile histogram with its own torch.histc call (B x grid_h x grid_w calls per batch),
which makes CLAHE the main cost of the torsion polar maps. Here all histograms of a batch come from ONE
bincount; clipping, LUT, tile interpolation and mapping are kornia's own code, so the result is identical
(torch.histc bins x in [0, 1] as floor(x * bins), x == 1 into the last bin, values outside ignored).
"""
import torch
import kornia.enhance as kornia_enhance


def _luts_one_bincount(tiles_x_im: torch.Tensor, num_bins: int = 256, clip: float = 40.0, diff: bool = False):
    """Drop-in for kornia.enhance.equalization._compute_luts (non-differentiable path)."""
    b, gh, gw, c, th, tw = tiles_x_im.shape
    pixels = th * tw
    tiles = tiles_x_im.reshape(-1, pixels)  # (T, pixels)
    n_tiles = tiles.shape[0]
    idx = (tiles.float() * num_bins).long().clamp_(0, num_bins - 1)
    idx += torch.arange(n_tiles, device=tiles.device).unsqueeze(1) * num_bins
    out_of_range = (tiles < 0) | (tiles > 1) | torch.isnan(tiles)  # histc ignores these
    idx[out_of_range] = n_tiles * num_bins
    histos = torch.bincount(idx.flatten(), minlength=n_tiles * num_bins + 1)[:-1].view(n_tiles, num_bins)
    histos = histos.to(tiles_x_im.dtype)

    if clip > 0.0:
        max_val = max(clip * pixels // num_bins, 1)
        histos.clamp_(max=max_val)
        clipped = pixels - histos.sum(1)
        residual = torch.remainder(clipped, num_bins)
        redist = (clipped - residual).div(num_bins)
        histos += redist[None].transpose(0, 1)
        v_range = torch.arange(num_bins, device=histos.device)
        mat_range = v_range.repeat(histos.shape[0], 1)
        histos += mat_range < residual[None].transpose(0, 1)

    lut_scale = (num_bins - 1) / pixels
    luts = (torch.cumsum(histos, 1) * lut_scale).clamp(0, num_bins - 1).floor()
    return luts.view((b, gh, gw, c, num_bins))


try:  # kornia's private tile helpers (kornia 0.8.x)
    from kornia.enhance import equalization as _kq

    _OK = all(hasattr(_kq, n) for n in ("_compute_tiles", "_compute_interpolation_tiles", "_compute_equalized_tiles"))
except Exception:  # pragma: no cover
    _kq, _OK = None, False


def equalize_clahe(imgs: torch.Tensor, clip_limit: float = 40.0, grid_size=(8, 8)) -> torch.Tensor:
    """CLAHE of a (B, C, H, W) float batch in [0, 1]; same result as kornia.enhance.equalize_clahe."""
    if not _OK or imgs.dim() != 4:
        return kornia_enhance.equalize_clahe(imgs, clip_limit=clip_limit, grid_size=grid_size)
    hist_tiles, img_padded = _kq._compute_tiles(imgs, grid_size, True)
    tile_size = (hist_tiles.shape[-2], hist_tiles.shape[-1])
    interp_tiles = _kq._compute_interpolation_tiles(img_padded, tile_size)
    luts = _luts_one_bincount(hist_tiles, clip=clip_limit)
    equalized = _kq._compute_equalized_tiles(interp_tiles, luts)
    eq = equalized.permute(0, 3, 1, 4, 2, 5).reshape_as(img_padded)
    h, w = imgs.shape[-2:]
    return eq[..., :h, :w]
