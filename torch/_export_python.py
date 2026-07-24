"""Path-cached ``torch.compiler.export_python`` decorator.

``torch.compiler.precompile`` captures a function ahead of time and lowers it to a
self-contained, human-readable Python source artifact plus an acceleration cache
(see ``torch/_precompile.py``). ``torch.compiler.export_python`` wraps that in
a decorator keyed off a file on disk: the first run writes the emitted
``python_code`` to ``path`` (and the cache to a ``.cache`` sidecar); every later
run reads the ``.py`` back and executes it instead of recompiling.

Because the artifact is readable, re-executable Python, ``path`` is meant to be
committed and hand-edited: an engineer or agent can "hill-climb" the generated
kernel in place. This is ejectable compilation -- the emitted source is the
source of truth and is always exec'd, so hand edits always take effect. The
sidecar cache is sticky: an edit that changes the source's code_hash does NOT
drop it. It stays and primes kernels best-effort (kernels the edited source no
longer references are simply left unused), so the unedited parts keep their warm
cache. Keeping the edited source correct is the caller's responsibility.
"""

import copy
import functools
import logging
import os
import tempfile
import threading
from collections.abc import Callable, Sequence
from typing import Any

import torch


log = logging.getLogger(__name__)


def _atomic_write(path: str, data: bytes) -> None:
    # Write to a temp file in the same directory, fsync it, then rename it into
    # place. os.replace is atomic, so an interrupted or concurrent writer never
    # leaves a half-written artifact that the presence-only load gate would read
    # as valid.
    dir_name = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(dir=dir_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


class ExportedPythonArtifact:
    """Materializes and disk-caches a ``torch.compiler.precompile`` artifact.

    Materialization is lazy and happens on the first call: if ``path`` exists the
    emitted Python (and any sidecar cache) is loaded from disk, otherwise the
    wrapped ``fn`` is precompiled against the example inputs and the result is
    written to disk. The loaded callable is reused for all subsequent calls in the
    process; a later process re-reads whatever is on disk.
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        path: str,
        backend: str,
        tracer: str,
        decompositions: dict | None,
        example_inputs: Sequence[object] | None,
    ) -> None:
        self._fn = fn
        self._path = path
        self._cache_path = path + ".cache"
        self._backend = backend
        self._tracer = tracer
        self._decompositions = decompositions
        self._example_inputs = None if example_inputs is None else tuple(example_inputs)
        self._loaded: Callable[..., Any] | None = None
        self._lock = threading.Lock()
        functools.update_wrapper(self, fn)

    def _precompile_and_save(self, args: tuple[Any, ...]) -> tuple[str, bytes]:
        example = self._example_inputs
        if example is None:
            # Capture runs fn once on the example inputs (real-mode make_fx), which
            # mutates them; deep-copy the live call args so capture side effects (in-
            # place input mutation, module buffer updates) do not leak onto the
            # caller before the artifact itself runs on the real args exactly once.
            try:
                example = copy.deepcopy(args)
            except Exception as e:
                from torch._precompile import PrecompileError

                raise PrecompileError(
                    "torch.compiler.export_python could not deep-copy the "
                    "first-call arguments to capture without mutating them (e.g. a "
                    "non-leaf tensor or a weight_norm module). Pass explicit "
                    "example_inputs=... to precompile against dedicated inputs."
                ) from e
        code, cache = torch.compiler.precompile(
            self._fn,
            *example,
            backend=self._backend,
            tracer=self._tracer,
            decompositions=self._decompositions,
        )
        parent = os.path.dirname(self._path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        # Write the cache first and the code last: the load gate keys off the code
        # file, so once it exists the matching cache is already present. Each file is
        # written atomically, but two processes that both pass the presence gate can
        # interleave their four writes and transiently pair codeA with cacheB. That
        # mismatch is not fatal: _load exec's the code for correctness and uses the
        # sidecar only to prime kernels best-effort, so a transient pairing costs at
        # most a cold kernel, not correctness.
        _atomic_write(self._cache_path, cache)
        _atomic_write(self._path, code.encode("utf-8"))
        return code, cache

    def _load_from_disk(self) -> tuple[str, bytes]:
        with open(self._path, encoding="utf-8") as f:
            code = f.read()
        cache = b""
        if os.path.exists(self._cache_path):
            with open(self._cache_path, "rb") as f:
                cache = f.read()
        return code, cache

    def _load(self, code: str, cache: bytes) -> Callable[..., Any]:
        api = torch.compiler.precompile
        if cache:
            try:
                # Ejectable compilation: the source at path is meant to be hand-edited,
                # which changes its code_hash. allow_stale_cache keeps the sidecar cache
                # sticky rather than dropping it -- the edited source is exec'd for
                # correctness and the cache primes kernels best-effort. The caller owns
                # the edited source's correctness.
                return api.load(code, cache, allow_stale_cache=True)
            except api.PrecompileError as e:
                # allow_stale_cache already tolerates edits, so a rejection here means
                # path is not a precompile artifact at all (parse failure) or its
                # backend tag disagrees with the cache -- a genuinely wrong pairing, not
                # an edit. Warn and JIT from source rather than exec-ing a foreign file
                # under the cache silently.
                log.warning(
                    "torch.compiler.export_python: load() rejected the artifact at %s "
                    "paired with %s (%s); JIT-ing from source without the cache.",
                    self._path,
                    self._cache_path,
                    e,
                )
        from torch._precompile import _make_inlined_forward

        return _make_inlined_forward(code)

    def _materialize(self, args: tuple[Any, ...]) -> Callable[..., Any]:
        if os.path.exists(self._path):
            code, cache = self._load_from_disk()
        else:
            code, cache = self._precompile_and_save(args)
        return self._load(code, cache)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs:
            raise TypeError(
                "torch.compiler.export_python artifacts are called "
                "positionally (the torch.compiler.precompile calling convention); "
                f"got keyword arguments {sorted(kwargs)}."
            )
        if self._loaded is None:
            with self._lock:
                if self._loaded is None:
                    self._loaded = self._materialize(args)
        return self._loaded(*args)


def export_python(
    *,
    path: str,
    backend: str = "inductor",
    tracer: str = "make_fx",
    decompositions: dict | None = None,
    example_inputs: Sequence[object] | None = None,
) -> Callable[[Callable[..., Any]], ExportedPythonArtifact]:
    """See :func:`torch.compiler.export_python`."""

    def decorator(fn: Callable[..., Any]) -> ExportedPythonArtifact:
        return ExportedPythonArtifact(
            fn,
            path=path,
            backend=backend,
            tracer=tracer,
            decompositions=decompositions,
            example_inputs=example_inputs,
        )

    return decorator
