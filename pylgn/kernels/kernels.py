from collections.abc import Callable
from typing import NoReturn

__all__ = ["create_non_separable_kernel"]


def create_non_separable_kernel() -> Callable[..., NoReturn]:
    def evaluate(t, x, y):
        raise NotImplementedError

    return evaluate
