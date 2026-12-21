from typing import TypeVar

from typing_extensions import TypeIs  # noqa: TID251  # narrows a duck-typed value to the Protocol its caller reads

_Shape = TypeVar("_Shape")


def has_attributes(
    value: object,
    shape: type[_Shape],
    *names: str,
) -> TypeIs[_Shape]:  # guard-ok: hasattr sees what __getattr__ serves, which Protocol isinstance skips on 3.12+
    for name in names:
        if not hasattr(value, name):
            return False
    return True


def require_attributes(value: object, shape: type[_Shape], *names: str) -> _Shape:
    for name in names:
        if not hasattr(value, name):
            getattr(value, name)  # raises the same AttributeError as the unchecked read did
            raise AttributeError(f"{type(value).__name__!r} object lacks {names!r}")
    return value
