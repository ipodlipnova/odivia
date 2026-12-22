"""Discover the library and sensor-example suites from the repository root."""

import unittest
from pathlib import Path


def load_tests(loader, tests, pattern):
    root = Path(__file__).resolve().parent
    for folder in ("tests", "examples/sensors"):
        # The examples import their sibling modules, so each directory is a test root.
        suite = unittest.TestLoader().discover(str(root / folder), pattern=pattern or "test*.py")
        if not suite.countTestCases():
            raise RuntimeError(f"No tests found in {folder}")
        tests.addTests(suite)
    return tests


if __name__ == "__main__":
    unittest.main()
