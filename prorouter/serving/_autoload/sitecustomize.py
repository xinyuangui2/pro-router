"""Enable the in-engine verifier hook in child processes.

`prorouter.serving.inengine.enable()` puts this directory on PYTHONPATH.
Python imports `sitecustomize` at interpreter start, before vLLM.
"""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))

if os.environ.get("PROROUTER_VLLM_INENGINE") == "1":
    try:
        from prorouter.serving import inengine
        inengine.enable(propagate=False)
    except Exception as exc:  # never break interpreter start
        print(f"[prorouter] in-engine verifier hook is off: {exc}", file=sys.stderr)

# Run the sitecustomize this one shadows, if there is one.
try:
    import importlib.machinery
    import importlib.util
    _spec = importlib.machinery.PathFinder.find_spec(
        "sitecustomize", [p for p in sys.path if os.path.abspath(p or ".") != _here])
    if _spec is not None and _spec.loader is not None:
        _spec.loader.exec_module(importlib.util.module_from_spec(_spec))
except Exception as exc:
    print(f"[prorouter] could not run the next sitecustomize: {exc}", file=sys.stderr)
