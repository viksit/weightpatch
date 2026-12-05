"""weightpatch: Sub-millisecond, zero-forgetting, bit-exact reversible 64 KB weight patches (.wsk)."""
from weightpatch.compiler import (
    capture_activation_and_sensitivity,
    capture_input_activation,
    compile_invariant_patch,
    compile_rank1_patch,
)
from weightpatch.fisher import (
    gram_schmidt_orthogonalize,
    invariant_neuron_subspace,
    woodbury_fisher_key,
)
from weightpatch.format import LayerDelta, Patch, inspect_wsk, load_wsk, save_wsk
from weightpatch.freehand import (
    LoopDetector,
    freehand_hooks_config,
    handle_freehand_hook,
    make_openai_patch_server,
)
from weightpatch.mlx_backend import MLXPatchRuntime, resolve_mlx_linear
from weightpatch.neural_head import LowRankResidualWhiteningHead
from weightpatch.plugin import PatchPlugin, make_admin_http_server
from weightpatch.runtime import (
    NormBudgetExceededError,
    PatchCompatibilityError,
    PatchRuntime,
    WeightPatchError,
    resolve_linear,
    tensor_sha256,
)
from weightpatch.store import PatchStore

__all__ = [
    "LayerDelta",
    "Patch",
    "PatchRuntime",
    "MLXPatchRuntime",
    "PatchStore",
    "PatchPlugin",
    "make_admin_http_server",
    "LoopDetector",
    "handle_freehand_hook",
    "freehand_hooks_config",
    "make_openai_patch_server",
    "LowRankResidualWhiteningHead",
    "WeightPatchError",
    "PatchCompatibilityError",
    "NormBudgetExceededError",
    "compile_rank1_patch",
    "compile_invariant_patch",
    "capture_input_activation",
    "capture_activation_and_sensitivity",
    "woodbury_fisher_key",
    "gram_schmidt_orthogonalize",
    "invariant_neuron_subspace",
    "save_wsk",
    "load_wsk",
    "inspect_wsk",
    "resolve_linear",
    "resolve_mlx_linear",
    "tensor_sha256",
]
__version__ = "0.2.0"
