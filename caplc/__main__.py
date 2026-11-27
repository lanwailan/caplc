"""CLI entrypoint for `python3 -m caplc`."""

import sys
from .cli import main

if __name__ == "__main__":
    sys.exit(main())
