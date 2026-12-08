"""A tiny, dependency-free registry used throughout the package.

Every extension point (probe sets, new-task corpora, fine-tuning methods,
decoders) is a ``Registry``.  Register either with the decorator form::

    @METHODS.register("sft")
    class SFTTrainer(FineTuner): ...

or imperatively::

    METHODS.register("sft", SFTTrainer)

and instantiate by name::

    trainer = METHODS.build("sft", **kwargs)
"""

from __future__ import annotations

from typing import Callable, Dict, Generic, Iterator, List, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, name: str):
        self.name = name
        self._items: Dict[str, T] = {}

    def register(self, key: str, obj: T | None = None):
        """Decorator or imperative registration. Raises on duplicate keys."""
        def _add(value: T) -> T:
            if key in self._items:
                raise KeyError(
                    f"{self.name!r} registry already has key {key!r}"
                )
            self._items[key] = value
            return value

        if obj is None:  # used as @register("key")
            return _add
        return _add(obj)

    def get(self, key: str) -> T:
        if key not in self._items:
            raise KeyError(
                f"{key!r} not in {self.name!r} registry. "
                f"Available: {sorted(self._items)}"
            )
        return self._items[key]

    def build(self, key: str, *args, **kwargs):
        """Look up ``key`` and call it with the given arguments."""
        factory: Callable = self.get(key)  # type: ignore[assignment]
        return factory(*args, **kwargs)

    def keys(self) -> List[str]:
        return sorted(self._items)

    def __contains__(self, key: str) -> bool:
        return key in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __repr__(self) -> str:
        return f"Registry({self.name!r}, keys={self.keys()})"
