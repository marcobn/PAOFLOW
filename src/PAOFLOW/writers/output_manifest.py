"""Back-compatibility name of :mod:`PAOFLOW.records.recorder`, where the run recorder moved.

Scripts that import ``record_function_call`` or ``recorded`` from here get the same module (one
module object, so a monkeypatch of either name reaches both) and a ``FutureWarning``.
"""

import sys
import warnings

from ..records import recorder

warnings.warn(
    'PAOFLOW.writers.output_manifest moved to PAOFLOW.records.recorder; import it from there.',
    FutureWarning,
    stacklevel=2,
)
sys.modules[__name__] = recorder
