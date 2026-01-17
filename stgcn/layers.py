"""
Compatibility shim.

The actual implementation is in `model/layers.py`.
Keeping this file avoids breaking older import paths (e.g. `import layers`).
"""

from model.layers import *  # noqa: F403,F401
