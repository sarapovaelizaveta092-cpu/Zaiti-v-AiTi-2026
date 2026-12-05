"""Read a PyTorch state_dict (.pt, zip format) into NumPy arrays WITHOUT PyTorch.

Only plain tensors/state_dicts saved with torch.save(model.state_dict()) are supported.
Nothing from the file is executed: unknown classes are refused (safe unpickler).
"""
import collections
import pickle
import zipfile
import numpy as np

_DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
           "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
           "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_,
           "BFloat16Storage": None}


class _StorageType:
    def __init__(self, name):
        self.name = name


def _rebuild_tensor_v2(storage, offset, size, stride, *_):
    data, dtype = storage
    item = np.dtype(dtype).itemsize
    if not size:
        return np.array(np.frombuffer(data, dtype=dtype, count=1, offset=offset*item)[0])
    arr = np.lib.stride_tricks.as_strided(
        np.frombuffer(data, dtype=dtype, offset=offset*item),
        shape=tuple(size), strides=tuple(s*item for s in stride))
    return np.array(arr)  # copy: independent, writable


class _Unpickler(pickle.Unpickler):
    def __init__(self, fh, archive, prefix):
        super().__init__(fh)
        self.archive, self.prefix = archive, prefix

    def find_class(self, module, name):
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch" and name in _DTYPES:
            if _DTYPES[name] is None:
                raise pickle.UnpicklingError(f"Unsupported dtype {name}")
            return _StorageType(name)
        raise pickle.UnpicklingError(f"Refused class {module}.{name}")

    def persistent_load(self, pid):
        kind, storage_type, key, _location, _numel = pid
        if kind != "storage":
            raise pickle.UnpicklingError("Unexpected persistent id")
        data = self.archive.read(f"{self.prefix}/data/{key}")
        return data, _DTYPES[storage_type.name]


def load_state_dict(path):
    with zipfile.ZipFile(path) as archive:
        pkl = [n for n in archive.namelist() if n.endswith("/data.pkl")]
        if len(pkl) != 1:
            raise ValueError("Not a zip-format torch file")
        prefix = pkl[0][:-len("/data.pkl")]
        with archive.open(pkl[0]) as fh:
            state = _Unpickler(fh, archive, prefix).load()
    return {k: np.asarray(v) for k, v in state.items()}
