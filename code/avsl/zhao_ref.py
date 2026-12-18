"""Original building blocks of Zhao et al. 2023 (KawhiZhao/Egocentric-Audio-Visual-Speaker-Localization), loaded by
file path so their model/__init__ (which pulls in pytorch_lightning) is never imported.
记什么: PositionalEncoding (transformer/Models.py), MultiHeadAttention + modified_nms + compute_distances (model/common.py)
"""
import importlib.util, os, sys

ZHAO = os.environ.get('ZHAO_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'third_party', 'zhao'))
sys.path.insert(0, ZHAO)


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ZHAO, rel))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


_common = _load('zhao_common', 'model/common.py')
_models = _load('zhao_tmodels', 'transformer/Models.py')
PositionalEncoding = _models.PositionalEncoding
MultiHeadAttention, modified_nms, compute_distances = _common.MultiHeadAttention, _common.modified_nms, _common.compute_distances


def modified_nms_fast(points, threshold_distance=6, peak_confidence=0):
    """Same output as Zhao's modified_nms (checked on random and trained maps), vectorised: a cell is kept when
    class-1 beats class-0 there, its class-1 score >= peak_confidence, and no cell in the (2t+1)^2 square around it
    that also has class-1 > class-0 has a strictly higher class-1 score. Returns [[row, col], ...] in row-major order."""
    import numpy as np
    from scipy.ndimage import maximum_filter
    p0, p1 = points[0], points[1]
    pos = p0 < p1
    q = np.where(pos, p1, -np.inf)
    mx = maximum_filter(q, size=2 * threshold_distance + 1, mode='constant', cval=-np.inf)
    keep = pos & (p1 >= peak_confidence) & (p1 >= mx)
    return np.argwhere(keep).tolist()
