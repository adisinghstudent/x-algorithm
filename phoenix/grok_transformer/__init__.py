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

"""grok_transformer: public API for the Grok-based transformer used in Phoenix.

This package provides a stable, importable surface over the lower-level
``grok`` module.  Downstream consumers (recsys_model, run_pipeline, grox
tasks, …) should import from here rather than from the raw ``grok`` module.

Public names
------------
TransformerConfig
    Dataclass holding transformer hyperparameters.  Use ``config.make()`` to
    obtain a ``Transformer`` (``TransformerModel``) instance.
TransformerModel
    Alias for ``grok.Transformer`` – a Haiku module that stacks decoder
    layers with RoPE attention.
inference
    Convenience function: wraps a ``TransformerModel`` in a pure Haiku
    transform and runs a single forward pass, returning output embeddings.
"""

from grok import Transformer as TransformerModel  # noqa: F401
from grok import TransformerConfig  # noqa: F401
from grok_transformer._inference import inference  # noqa: F401

__all__ = ["TransformerConfig", "TransformerModel", "inference"]
