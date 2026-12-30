# -*- coding: utf-8 -*-

"""
Makes the CLI runnable as ``python -m pepflex``.

The installed console script ``pepflex`` is the normal entry point; this module
is the equivalent for a source checkout that has not been installed, and is
what the test suite invokes as a subprocess.
"""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
