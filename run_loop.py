"""Launch the clocked ssRF loop GUI. See ``ssrf_loop.cli`` for usage."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ssrf_loop.cli import main

if __name__ == '__main__':
    sys.exit(main())