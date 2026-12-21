import json
import math
from collections.abc import Callable
from typing import Final, Protocol

from pydantic import BaseModel, TypeAdapter
from pydantic_core import to_jsonable_python
from typing_extensions import Never

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.litellm_core_utils.attribute_shapes import require_attributes

UNSERIALIZABLE_OBJECT: Final = "Unserializable Object"


class _Orderable(Protocol):
    def __lt__(self, other: Never, /) -> bool: ...


def _orderable(value: object) -> _Orderable:
    return require_attributes(value, _Orderable, "__lt__")


def strip_null_bytes(value: str) -> str:
    """Strip NUL bytes, which PostgreSQL text/jsonb columns reject (error 22P05)."""
    return value.replace("\x00", "")


def _finite_or_none(value: float | None) -> float | None:
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _bounded(value: float | None, integer_limit: int | None) -> float | None:
    if integer_limit is None or isinstance(value, bool) or not isinstance(value, int):
        return value
    return max(-integer_limit, min(integer_limit, value))


_MAX_DEPTH_EXCEEDED: Final = "MaxDepthExceeded"
_CIRCULAR_REFERENCE: Final = "CircularReference Detected"


def _serialize_plain(obj: object, seen: set[int], depth: int, max_depth: int) -> object:
    """``_serialize`` specialized for the no-transform, default-option case.

    Primitives are handled inline by container loops so the common JSON tree
    needs one Python call per container instead of one per leaf.
    """
    if depth > max_depth:
        return _MAX_DEPTH_EXCEEDED
    obj_type: Final = type(obj)
    if obj_type is str:
        return obj.replace("\x00", "") if "\x00" in obj else obj
    if obj_type is int or obj_type is float or obj_type is bool or obj is None:
        return obj
    if isinstance(obj, str):
        return obj.replace("\x00", "") if "\x00" in obj else obj
    if isinstance(obj, (int, float, bool)):
        return obj
    obj_id: Final = id(obj)
    if obj_id in seen:
        return _CIRCULAR_REFERENCE
    seen.add(obj_id)
    next_depth: Final = depth + 1
    if isinstance(obj, dict):
        if next_depth > max_depth:
            mapping_result: dict[str, object] = {
                (k.replace("\x00", "") if "\x00" in k else k): _MAX_DEPTH_EXCEEDED
                for k in obj
                if isinstance(k, str)
            }
        else:
            mapping_result = {}
            for k, v in obj.items():
                if not isinstance(k, str):
                    continue
                clean_k: Final = k.replace("\x00", "") if "\x00" in k else k
                value_type: Final = type(v)
                if value_type is int or value_type is float or value_type is bool or v is None:
                    mapping_result[clean_k] = v
                elif value_type is str:
                    mapping_result[clean_k] = v.replace("\x00", "") if "\x00" in v else v
                elif isinstance(v, (int, float, bool)):
                    mapping_result[clean_k] = v
                elif isinstance(v, str):
                    mapping_result[clean_k] = v.replace("\x00", "") if "\x00" in v else v
                else:
                    mapping_result[clean_k] = _serialize_plain(v, seen, next_depth, max_depth)
        seen.remove(obj_id)
        return mapping_result
    if isinstance(obj, list):
        if next_depth > max_depth:
            list_result: list[object] = [_MAX_DEPTH_EXCEEDED] * len(obj)
        else:
            list_result = []
            append: Final = list_result.append
            for item in obj:
                item_type: Final = type(item)
                if item_type is int or item_type is float or item_type is bool or item is None:
                    append(item)
                elif item_type is str:
                    append(item.replace("\x00", "") if "\x00" in item else item)
                elif isinstance(item, (int, float, bool)):
                    append(item)
                elif isinstance(item, str):
                    append(item.replace("\x00", "") if "\x00" in item else item)
                else:
                    append(_serialize_plain(item, seen, next_depth, max_depth))
        seen.remove(obj_id)
        return list_result
    if isinstance(obj, tuple):
        if next_depth > max_depth:
            tuple_result: tuple[object, ...] = (_MAX_DEPTH_EXCEEDED,) * len(obj)
        else:
            tuple_items: list[object] = []
            append = tuple_items.append
            for item in obj:
                item_type: Final = type(item)
                if item_type is int or item_type is float or item_type is bool or item is None:
                    append(item)
                elif item_type is str:
                    append(item.replace("\x00", "") if "\x00" in item else item)
                elif isinstance(item, (int, float, bool)):
                    append(item)
                elif isinstance(item, str):
                    append(item.replace("\x00", "") if "\x00" in item else item)
                else:
                    append(_serialize_plain(item, seen, next_depth, max_depth))
            tuple_result = tuple(tuple_items)
        seen.remove(obj_id)
        return tuple_result
    if isinstance(obj, set):
        if next_depth > max_depth:
            members: list[object] = [_MAX_DEPTH_EXCEEDED] * len(obj)
        else:
            members = []
            append = members.append
            for item in obj:
                item_type: Final = type(item)
                if item_type is int or item_type is float or item_type is bool or item is None:
                    append(item)
                elif item_type is str:
                    append(item.replace("\x00", "") if "\x00" in item else item)
                elif isinstance(item, (int, float, bool)):
                    append(item)
                elif isinstance(item, str):
                    append(item.replace("\x00", "") if "\x00" in item else item)
                else:
                    append(_serialize_plain(item, seen, next_depth, max_depth))
        present: Final = sorted(_orderable(member) for member in members if member is not None)
        set_result: Final = present + [None] * members.count(None)
        seen.remove(obj_id)
        return set_result
    if isinstance(obj, BaseModel):
        dumped: Final = obj.model_dump()
        model_result: Final = _serialize_plain(dumped, seen, next_depth, max_depth)
        seen.remove(obj_id)
        return model_result
    # Fall back to string conversion for non-serializable objects.
    try:
        return strip_null_bytes(str(obj))
    except Exception:
        return UNSERIALIZABLE_OBJECT


def safe_json_structure(
    data: object,
    max_depth: int = DEFAULT_MAX_RECURSE_DEPTH,
    value_transform: Callable[[str | None, str], str] | None = None,
    key: str | None = None,
    *,
    non_finite_as_null: bool = False,
    integer_limit: int | None = None,
) -> object:
    """
    Rebuild data out of JSON-native pieces while detecting circular references.
    If a circular reference is detected then a marker string is returned.
    NUL bytes are stripped from strings to prevent PostgreSQL 22P05 errors. With
    non_finite_as_null, NaN and infinite floats become null, since jsonb rejects them.
    With integer_limit, integers are clamped to that magnitude.

    value_transform, when given, is applied to every string leaf (and to the
    str() fallback for non-serializable objects) with the mapping key the leaf
    was reached under, so callers can rewrite values without touching structure.
    key is the mapping key data itself was reached under, when the caller has one.
    """
    if value_transform is None and not non_finite_as_null and integer_limit is None:
        return _serialize_plain(data, set(), 0, max_depth)

    def _transform(key: str | None, value: str) -> str:
        return value if value_transform is None else value_transform(key, value)

    def _serialize(obj: object, seen: set[int], depth: int, key: str | None = None) -> object:
        # Check for maximum depth.
        if depth > max_depth:
            return "MaxDepthExceeded"
        # Base-case: if it is a primitive, simply return it.
        if isinstance(obj, str):
            cleaned = obj.replace("\x00", "") if "\x00" in obj else obj
            return _transform(key, cleaned)
        if isinstance(obj, (int, float, bool, type(None))):
            bounded: Final = _bounded(obj, integer_limit)
            return _finite_or_none(bounded) if non_finite_as_null else bounded
        # Check for circular reference.
        if id(obj) in seen:
            return "CircularReference Detected"
        seen.add(id(obj))
        if isinstance(obj, dict):
            mapping_result: Final = {
                (clean_k := k.replace("\x00", "") if "\x00" in k else k): _serialize(v, seen, depth + 1, clean_k)
                for k, v in obj.items()
                if isinstance(k, str)
            }
            seen.remove(id(obj))
            return mapping_result
        elif isinstance(obj, list):
            list_result: Final = [_serialize(item, seen, depth + 1, key) for item in obj]
            seen.remove(id(obj))
            return list_result
        elif isinstance(obj, tuple):
            tuple_result: Final = tuple(_serialize(item, seen, depth + 1, key) for item in obj)
            seen.remove(id(obj))
            return tuple_result
        elif isinstance(obj, set):
            members: Final = [_serialize(item, seen, depth + 1, key) for item in obj]
            present: Final = sorted(_orderable(member) for member in members if member is not None)
            set_result: Final = present + [None] * members.count(None)
            seen.remove(id(obj))
            return set_result
        elif isinstance(obj, BaseModel):
            dumped: Final = obj.model_dump()
            model_result: Final = _serialize(dumped, seen, depth + 1, key)
            seen.remove(id(obj))
            return model_result
        else:
            # Fall back to string conversion for non-serializable objects.
            try:
                return _transform(key, strip_null_bytes(str(obj)))
            except Exception:
                return UNSERIALIZABLE_OBJECT

    return _serialize(data, set(), 0, key)


def _plain_is_clean(obj: object, seen: set[int], depth: int, max_depth: int) -> bool:
    """True when ``_serialize_plain(obj)`` would carry the same JSON values unchanged."""
    if depth > max_depth:
        return False
    obj_type: Final = type(obj)
    if obj_type is str:
        return "\x00" not in obj
    if obj_type is int or obj_type is float or obj_type is bool or obj is None:
        return True
    if isinstance(obj, (str, int, float, bool)):
        return False
    obj_id: Final = id(obj)
    if obj_id in seen:
        return False
    if isinstance(obj, dict):
        if not obj:
            return True
        if depth + 1 > max_depth:
            return False
        seen.add(obj_id)
        clean = True
        for key, value in obj.items():
            if type(key) is not str or "\x00" in key:
                clean = False
                break
            value_type: Final = type(value)
            if value_type is str:
                if "\x00" in value:
                    clean = False
                    break
            elif value_type is int or value_type is float or value_type is bool or value is None:
                continue
            elif not _plain_is_clean(value, seen, depth + 1, max_depth):
                clean = False
                break
        seen.remove(obj_id)
        return clean
    if isinstance(obj, list):
        if not obj:
            return True
        if depth + 1 > max_depth:
            return False
        seen.add(obj_id)
        clean = True
        for item in obj:
            item_type: Final = type(item)
            if item_type is str:
                if "\x00" in item:
                    clean = False
                    break
            elif item_type is int or item_type is float or item_type is bool or item is None:
                continue
            elif not _plain_is_clean(item, seen, depth + 1, max_depth):
                clean = False
                break
        seen.remove(obj_id)
        return clean
    if isinstance(obj, tuple):
        if not obj:
            return True
        if depth + 1 > max_depth:
            return False
        seen.add(obj_id)
        clean = True
        for item in obj:
            item_type: Final = type(item)
            if item_type is str:
                if "\x00" in item:
                    clean = False
                    break
            elif item_type is int or item_type is float or item_type is bool or item is None:
                continue
            elif not _plain_is_clean(item, seen, depth + 1, max_depth):
                clean = False
                break
        seen.remove(obj_id)
        return clean
    return False


def safe_dumps(
    data: object,
    max_depth: int = DEFAULT_MAX_RECURSE_DEPTH,
    value_transform: Callable[[str | None, str], str] | None = None,
    *,
    non_finite_as_null: bool = False,
) -> str:
    """Serialize data to JSON text through safe_json_structure."""
    if value_transform is None and not non_finite_as_null and _plain_is_clean(data, set(), 0, max_depth):
        return json.dumps(data, default=str)
    return json.dumps(
        safe_json_structure(data, max_depth, value_transform, non_finite_as_null=non_finite_as_null), default=str
    )


_JSONABLE: Final = TypeAdapter(object)


def jsonable_or_str(value: object) -> object:
    try:
        return _JSONABLE.validate_python(to_jsonable_python(value, fallback=str))
    except ValueError:
        return str(value)
