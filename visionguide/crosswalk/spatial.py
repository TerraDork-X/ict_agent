"""Spatial correction to the global-average endpoint ensemble."""
import torch
from torch.nn.functional import adaptive_avg_pool2d


def spatial_features(feature_map):
    grid = adaptive_avg_pool2d(feature_map, (2, 2))
    return grid.reshape(len(grid), -1, 4, 2, 2).mean(2).flatten(1)


def corrected_endpoints(model, feature_map):
    pooled = feature_map.mean((2, 3))
    heads = getattr(model, 'fusion_heads', (model.regression_direction,))
    base = torch.stack([head(pooled) for head in heads]).mean(0)
    correction = getattr(model, 'spatial_correction', None)
    if correction is not None:
        grid = spatial_features(feature_map)
        base = base + (grid - correction['mean']) @ correction['weight'] + correction['bias']
    return base
