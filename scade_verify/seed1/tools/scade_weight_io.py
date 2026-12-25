"""Pure-stdlib/numpy reader for the PyTorch .pt state_dict files.

The zip archives produced by torch.save contain a pickled OrderedDict whose
tensors point to raw little-endian float32 storage files.  This module rebuilds
the tensors without importing torch, so the SCADE generator and the verification
mirror can run in a lightweight Python environment.
"""
from __future__ import annotations
import collections
import io
import os
import pickle
import zipfile
import numpy as np


class _StorageRef:
    def __init__(self, key, numel):
        self.key = key
        self.numel = numel


class _TensorRef:
    def __init__(self, storage, offset, size, stride):
        self.storage = storage
        self.offset = offset
        self.size = tuple(int(v) for v in size)
        self.stride = tuple(int(v) for v in stride)


def _rebuild_tensor_v2(storage, offset, size, stride, requires_grad=False,
                       backward_hooks=None, metadata=None):
    return _TensorRef(storage, offset, size, stride)


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch":
            if name.endswith("Storage"):
                return name
            raise ValueError("unexpected torch class: %s" % name)
        if module == "_codecs" and name == "encode":
            return lambda x, *a: x
        return super().find_class(module, name)

    def persistent_load(self, pid):
        _typ, _cls, key, _loc, numel = pid
        return _StorageRef(key, numel)


def load_pt_weights(path):
    """Return an OrderedDict name -> float64 ndarray reconstructed from .pt."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        pkl = [n for n in names if n.endswith("/data.pkl")
               or n.endswith("data.pkl")][0]
        prefix = pkl[:-len("data.pkl")]
        obj = _Unpickler(io.BytesIO(z.read(pkl))).load()
        out = collections.OrderedDict()
        raw_cache = {}
        for name, val in obj.items():
            if not isinstance(val, _TensorRef):
                continue
            key = val.storage.key
            if key not in raw_cache:
                raw_cache[key] = np.frombuffer(
                    z.read(prefix + "data/" + key), dtype="<f4"
                ).astype(np.float64)
            buf = raw_cache[key]
            count = int(np.prod(val.size)) if val.size else 1
            flat = buf[val.offset:val.offset + count]
            out[name] = flat.reshape(val.size).copy()
        return out


def load_members(models_dir, n=5):
    return [load_pt_weights(os.path.join(models_dir, "denoiser_%d.pt" % i))
            for i in range(n)]


if __name__ == "__main__":
    import sys
    members = load_members(sys.argv[1] if len(sys.argv) > 1 else
                           "source/ai_adaptive_filter/artifacts/models")
    for i, sd in enumerate(members):
        n = sum(v.size for v in sd.values())
        print("member %d: %d parameters" % (i, n))
        for k, v in sd.items():
            print("  %-24s %-16s %.6f .. %.6f" % (k, v.shape, v.min(), v.max()))
