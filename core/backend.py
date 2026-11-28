"""GPU backend detection (Apple MLX)."""
from __future__ import annotations

_mx = None
_err = None


def mlx():
    """Return the mlx.core module, or None when MLX is not usable."""
    global _mx, _err
    if _mx is None and _err is None:
        try:
            import mlx.core as mx  # type: ignore

            mx.eval(mx.zeros((2,)) + 1)
            # do not let freed GPU buffers pile up in MLX's cache (16 GB machine)
            try:
                mx.set_cache_limit(512 * 1024 * 1024)
            except Exception:  # noqa: BLE001
                pass
            _mx = mx
        except Exception as exc:  # pragma: no cover - machine dependent
            _err = str(exc)
    return _mx


def info() -> dict:
    mx = mlx()
    if mx is None:
        return {"gpu": False, "error": _err}
    return {"gpu": True, "device": str(mx.default_device()), "mlx": getattr(mx, "__version__", "?")}


def release():
    """Free cached GPU buffers after a case is dropped."""
    import gc

    gc.collect()
    mx = mlx()
    if mx is not None:
        try:
            mx.clear_cache()
        except Exception:  # noqa: BLE001
            pass
