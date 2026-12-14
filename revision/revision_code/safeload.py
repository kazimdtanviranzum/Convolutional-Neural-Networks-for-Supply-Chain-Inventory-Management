"""Whitelisted unpickler for the model checkpoints.

Only the classes listed below can be constructed while loading; anything else
raises.  Tensor storages are decoded with torch.load(weights_only=True).
"""
import io
import pickle

import torch

_ALLOWED = {
    ("copyreg", "_reconstructor"), ("builtins", "object"), ("builtins", "set"),
    ("builtins", "frozenset"), ("builtins", "slice"),
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter"),
    ("torch", "Size"), ("torch", "float32"), ("torch", "int64"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.dtypes", "Float64DType"), ("numpy.dtypes", "Float32DType"),
    ("numpy.dtypes", "Int64DType"),
    ("sklearn.preprocessing._data", "StandardScaler"),
    ("scim.models", "Surrogate"), ("scim.models", "CNNCostPredictor"),
    ("scim.policies", "PPOProduction"),
}
_TORCH_NN = {"Sequential", "Linear", "Conv1d", "ReLU", "Tanh", "Dropout",
             "AdaptiveAvgPool1d", "Flatten"}


def _safe_load_from_bytes(b):
    return torch.load(io.BytesIO(b), weights_only=True)


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return _safe_load_from_bytes
        if module.startswith("torch.nn.modules.") and name in _TORCH_NN:
            return super().find_class(module, name)
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked: {module}.{name}")


def load(path):
    with open(path, "rb") as f:
        return SafeUnpickler(f).load()
