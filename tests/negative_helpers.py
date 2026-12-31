"""Invoke intentionally invalid public inputs at their normal validation boundary."""

from collections.abc import Callable, Mapping

import pytest

from enjade import SceneCfg


def expect_failure(
    function: Callable[..., object],
    error: type[Exception],
    match: str | None,
    /,
    *args: object,
    **kwargs: object,
) -> None:
    with pytest.raises(error, match=match):
        function(*args, **kwargs)


def _compile_scene(
    constructor: Callable[..., SceneCfg], fields: Mapping[str, object]
) -> None:
    constructor(**fields).to_model()


def expect_scene_failure(
    error: type[Exception], match: str | None, /, **kwargs: object
) -> None:
    with pytest.raises(error, match=match):
        _compile_scene(SceneCfg, kwargs)
