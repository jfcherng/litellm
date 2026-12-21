"""Small content-verified caches for serialization on integration payloads.

Repeat requests often carry identical tool schemas / message histories, and both
``safe_dumps`` and ``str()`` on a large payload cost real CPU.  Payloads are
fingerprinted with ``marshal`` (a fast C encoder that preserves container types,
dict insertion order and scalar values), so a cache hit is only returned when
the current value is structurally identical to the one that produced the cached
string.  Values ``marshal`` cannot encode simply bypass the cache.
"""

import json
import marshal
from collections import OrderedDict
from typing import Final

from litellm.litellm_core_utils.safe_json_dumps import safe_dumps

_MAX_BUCKETS: Final = 12
_MAX_PER_BUCKET: Final = 2
_CACHE: "OrderedDict[object, list[tuple[bytes, str]]]" = OrderedDict()


def _coarse_key(data: object, kind: str) -> object:
    data_type = type(data)
    if data_type is dict:
        return (kind, "dict", len(data), tuple(data.keys()))
    if data_type is list:
        return (kind, "list", len(data))
    return (kind, data_type.__name__, id(data))


def _cached(kind: str, data: object, compute) -> str:
    try:
        key: Final = _coarse_key(data, kind)
        fingerprint: Final = marshal.dumps(data)
    except Exception:
        return compute(data)
    try:
        bucket: Final = _CACHE.get(key)
        if bucket is not None:
            for cached_fingerprint, serialized in bucket:
                if cached_fingerprint == fingerprint:
                    return serialized
    except Exception:
        bucket = None
    result: Final = compute(data)
    try:
        if bucket is None:
            if len(_CACHE) >= _MAX_BUCKETS:
                _CACHE.popitem(last=False)
            bucket = []
            _CACHE[key] = bucket
        bucket.append((fingerprint, result))
        if len(bucket) > _MAX_PER_BUCKET:
            bucket.pop(0)
    except Exception:
        pass
    return result


def cached_safe_dumps(data: object, kind: str) -> str:
    return _cached(kind, data, safe_dumps)


def cached_str_repr(data: object, kind: str) -> str:
    return _cached(kind, data, str)


def cached_json_dumps(data: object, kind: str) -> str:
    return _cached(kind, data, json.dumps)
