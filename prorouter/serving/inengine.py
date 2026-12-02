"""Run the verifier inside vLLM without changing the vLLM installation.

`enable()` installs an import hook. When Python imports one of the 11 vLLM
modules the in-engine verifier touches, the hook reads the installed source,
applies `vllm_patch/in_engine_head.patch` to it in memory and executes the
result. No file on disk changes, and `git` is not needed. The code that runs is
the same as after `prorouter patch-vllm`.

The hook must be active before vLLM is imported, in every process. vLLM starts
its engine core and its workers as child processes, so `enable()` also sets
`PROROUTER_VLLM_INENGINE=1` and puts a small `sitecustomize` on `PYTHONPATH`;
child processes then enable the hook at interpreter start.

    PROROUTER_VLLM_INENGINE=1 python -m prorouter.serving.run_pipeline ...

or, in your own process, before any `import vllm`:

    from prorouter.serving import inengine
    inengine.enable()
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import os
import re
import sys
from pathlib import Path
from typing import Optional

ENV = "PROROUTER_VLLM_INENGINE"
BASE_VERSION = "0.19.1"
PATCH = Path(__file__).parent / "vllm_patch" / "in_engine_head.patch"
_AUTOLOAD = str(Path(__file__).parent / "_autoload")
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class PatchError(RuntimeError):
    pass


def parse_patch(text: str) -> dict:
    """Parse a unified diff into `{path: [(old_start, [lines])]}`.

    Each hunk line keeps its leading ' ', '+' or '-'.
    """
    files: dict = {}
    hunks = None
    body = None
    for line in text.splitlines(keepends=True):
        if line.startswith("+++ "):
            path = line[4:].strip()
            hunks = files.setdefault(path[2:] if path.startswith("b/") else path, [])
            body = None
        elif line.startswith("@@") and hunks is not None:
            m = _HUNK.match(line)
            body = []
            hunks.append((int(m.group(1)), body))
        elif line.startswith(("diff --git", "--- ", "index ", "new file")):
            body = None
        elif body is not None and line[:1] in (" ", "+", "-"):
            body.append(line)
    return files


def apply_hunks(source: str, hunks: list, name: str = "<source>") -> str:
    """Apply hunks strictly: every context and removed line must match."""
    old = source.splitlines(keepends=True)
    out, pos = [], 0
    for start, body in hunks:
        at = max(start - 1, 0)
        if at < pos:
            raise PatchError(f"{name}: overlapping hunks")
        out.extend(old[pos:at])
        pos = at
        for line in body:
            tag, text = line[0], line[1:]
            if tag == "+":
                out.append(text)
                continue
            if pos >= len(old) or old[pos] != text:
                raise PatchError(
                    f"{name}: line {pos + 1} does not match the patch. The "
                    f"installed vLLM is not stock {BASE_VERSION}.")
            if tag == " ":
                out.append(text)
            pos += 1
    out.extend(old[pos:])
    return "".join(out)


class _Loader(importlib.abc.SourceLoader):
    def __init__(self, path: str, source: str):
        self._path, self._source = path, source

    def get_filename(self, fullname):
        return self._path

    def get_data(self, path):
        return self._source.encode()

    def get_code(self, fullname):
        # Never use a cached .pyc: it holds the unpatched module.
        return self.source_to_code(self._source, self._path)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, modules: dict):
        self.modules = modules   # fullname -> (path, patched source)

    def find_spec(self, fullname, path=None, target=None):
        hit = self.modules.get(fullname)
        if hit is None:
            return None
        # spec_from_file_location sets `__file__` on every Python version;
        # spec_from_loader stopped doing so for custom loaders in newer ones.
        is_pkg = hit[0].endswith("__init__.py")
        return importlib.util.spec_from_file_location(
            fullname, hit[0], loader=_Loader(*hit),
            submodule_search_locations=[os.path.dirname(hit[0])] if is_pkg else None)


def _module_name(rel: str) -> str:
    parts = rel[:-3].split("/")
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def build(site_dir: Path, patch: Path = PATCH) -> dict:
    """Patch every target file under `site_dir` in memory."""
    modules = {}
    for rel, hunks in parse_patch(patch.read_text()).items():
        path = site_dir / rel
        source = path.read_text() if path.exists() else ""
        modules[_module_name(rel)] = (str(path), apply_hunks(source, hunks, rel))
    return modules


def is_enabled() -> bool:
    return any(isinstance(f, _Finder) for f in sys.meta_path)


def _propagate() -> None:
    os.environ[ENV] = "1"
    paths = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if _AUTOLOAD not in paths:
        os.environ["PYTHONPATH"] = os.pathsep.join([_AUTOLOAD] + paths)


def enable(propagate: bool = True, package: str = "vllm",
           patch: Path = PATCH, check_version: bool = True) -> bool:
    """Activate the hook. Returns False when vLLM is already patched on disk.

    Raises `PatchError` when vLLM is missing, is not version 0.19.1, does not
    match the patch, or was imported before this call.
    """
    if is_enabled():
        return True
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        raise PatchError(f"{package} is not installed")
    site_dir = Path(list(spec.submodule_search_locations)[0]).resolve().parent
    if check_version:
        from importlib.metadata import PackageNotFoundError, version
        try:
            found = version(package)
        except PackageNotFoundError:
            found = None
        if found is not None and found != BASE_VERSION:
            raise PatchError(f"the in-engine verifier needs vllm=={BASE_VERSION}; "
                             f"found vllm=={found}")
    files = parse_patch(patch.read_text())
    new_files = [rel for rel, hunks in files.items() if hunks and hunks[0][0] == 0]
    if new_files and all((site_dir / rel).exists() for rel in new_files):
        if propagate:
            os.environ[ENV] = "1"
        return False   # `prorouter patch-vllm` was already applied on disk
    modules = build(site_dir, patch)
    loaded = sorted(m for m in modules if m in sys.modules)
    if loaded:
        raise PatchError("enable() must run before vLLM is imported; already "
                         "imported: " + ", ".join(loaded))
    sys.meta_path.insert(0, _Finder(modules))
    if propagate:
        _propagate()
    return True


def enable_from_env() -> None:
    """Call `enable()` when `PROROUTER_VLLM_INENGINE=1`. Used by the engine actors."""
    if os.environ.get(ENV) == "1":
        enable()
