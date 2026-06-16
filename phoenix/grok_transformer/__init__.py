# Copyright 2026 X.AI Corp.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""grok_transformer: public API for the Grok-based transformer.

This package refactors the core transformer implementation from grok.py into a
structured, importable sub-package.  External consumers should import only from
here; the internal grok.py module is still importable for backwards-compat.

Public API:
    TransformerConfig  – dataclass holding all model hyper-parameters.
    TransformerModel   – thin wrapper around Transformer that owns the haiku
                         transform and provides a clean call/init interface.
    inference          – convenience function: run one forward pass and return
                         output embeddings as a jax.Array.
"""

from grok_transformer._model import TransformerModel
from grok_transformer._config import TransformerConfig
from grok_transformer._inference import inference

__all__ = [
    "TransformerConfig",
    "TransformerModel",
    "inference",
]
