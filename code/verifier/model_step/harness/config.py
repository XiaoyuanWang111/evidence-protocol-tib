"""Settings of the model step's harness. Each one is read from an environment variable:

  VERIFIER_ENDPOINT            the URL of an OpenAI-compatible chat completions endpoint (required for a live call)
  VERIFIER_API_KEY             the bearer key sent to it (default: none)
  VERIFIER_MODEL               the model id (default: the model of the published runs)
  VERIFIER_CA_BUNDLE           a CA file for an https endpoint (SSL_CERT_FILE takes precedence)
  VERIFIER_SCRATCH             caches, probes and the sandbox's working folders (default: a folder in the temp dir)
  VERIFIER_PYTHON              the interpreter that runs model-written scripts, with numpy, pandas and scipy; the
                               sandbox user must be able to read it (default: this interpreter)
  VERIFIER_PERMISSION_GUARDS   colon-separated folders the sandbox user must not be able to list (default: none)
  VERIFIER_SENSITIVE_PATHS     colon-separated paths the self-check expects to be closed inside the sandbox
                               (default: the home folder)
"""

import os
import sys
import tempfile


def _default_scratch():
    return os.path.join(tempfile.gettempdir(), "verifier_model_step")


def _default_python():
    return sys.executable


SCRATCH = os.environ.get("VERIFIER_SCRATCH") or _default_scratch()
VENV = os.environ.get("VERIFIER_PYTHON") or _default_python()
# A second layer under the mount namespace: run_script refuses the full mode while the sandbox user could list one.
PERMISSION_GUARDS = tuple(p for p in (os.environ.get("VERIFIER_PERMISSION_GUARDS") or "").split(":") if p)
# Paths that sandbox.selfcheck must find closed to a sandboxed script.
SENSITIVE_PATHS = tuple(p for p in (os.environ.get("VERIFIER_SENSITIVE_PATHS") or os.path.expanduser("~")).split(":")
                        if p)

ENDPOINT = os.environ.get("VERIFIER_ENDPOINT") or ""
MODEL = os.environ.get("VERIFIER_MODEL") or "deepseek-ai/DeepSeek-V4-Flash"
API_KEY = os.environ.get("VERIFIER_API_KEY") or ""
PRICE = {"input": 0.09, "cached": 0.018, "output": 0.18}  # per million tokens: input, cached input, output
CA_BUNDLE = os.environ.get("VERIFIER_CA_BUNDLE") or ""


def scratch(*parts):
    """A folder under SCRATCH, created if missing."""
    path = os.path.join(SCRATCH, *parts)
    os.makedirs(path, exist_ok=True)
    return path
