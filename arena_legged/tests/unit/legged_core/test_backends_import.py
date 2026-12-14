"""The backend registry imports no inference runtime until a backend is created."""

from __future__ import annotations

import subprocess
import sys


def test_importing_the_registry_loads_neither_torch_nor_onnxruntime() -> None:
    probe = "import sys\nimport arena_legged.backends\nprint(sorted({'torch', 'onnxruntime'} & set(sys.modules)))"
    assert subprocess.run([sys.executable, "-c", probe], check=True, capture_output=True, text=True).stdout.strip() == "[]"
