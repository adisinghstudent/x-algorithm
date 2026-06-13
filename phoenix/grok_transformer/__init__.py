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

"""grok_transformer – public API for the Grok-based transformer used in Phoenix.

This package re-exports the core transformer primitives and provides a
convenience :func:`inference` wrapper so callers do not need to deal with
Haiku's functional transform API directly.

Exports
-------
TransformerConfig
    Dataclass holding all hyperparameters needed to build a :class:`TransformerModel`.
TransformerModel
    The Grok-ported multi-layer transformer (alias of :class:`grok.Transformer`).
inference
    Stateless forward-pass helper: initialises parameters and runs the model
    on a single batch of embeddings.
"""

from __future__ import annotations

from grok_transformer._model import TransformerConfig, TransformerModel, inference

__all__ = ["TransformerConfig", "TransformerModel", "inference"]
