"""pytest configuration for the phoenix test suite.

Ensures that the phoenix/ directory is on sys.path so that local modules
(grok, grok_transformer, recsys_model, run_pipeline, etc.) can be imported
without needing an editable install.
"""
from __future__ import annotations

import sys
from pathlib import Path

# phoenix/ is this file's parent directory.
PHOENIX_DIR = Path(__file__).parent
if str(PHOENIX_DIR) not in sys.path:
    sys.path.insert(0, str(PHOENIX_DIR))
