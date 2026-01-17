"""
Compatibility shim.

The actual implementation is in `model/models.py`.
Keeping this file avoids breaking older import paths (e.g. `import models`).
"""

from model.models import *  # noqa: F403,F401
