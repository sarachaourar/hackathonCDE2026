"""Paths relative to the repository root, so the commands work from the root or from Group_A_Siamese_KPConv/.

Layout expected (all gitignored): data/1-Lidar05/{Train,Val,Test}/, weights/*.pt, runs/, results/.
"""
import os

GROUP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # Group_A_Siamese_KPConv/
REPO_ROOT = os.path.dirname(GROUP_DIR)                                     # twin_kpconv/


def resolve(path):
    """Absolute path: kept; relative path that exists from the current folder: kept; otherwise from the repo root."""
    if path is None or os.path.isabs(path) or os.path.exists(path):
        return path
    return os.path.join(REPO_ROOT, path)
