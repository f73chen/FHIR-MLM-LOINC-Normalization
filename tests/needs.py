"""Skips the tests whose inputs are not in the repository.

The repository has no MIMIC-IV data, LOINC tables, or FHIR-MLM code, so a fresh clone cannot run every
test. A test that reads such a file names it here. When the file is missing, the test is skipped and
the reason names the file. Any other error still fails the test.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import locations  # noqa: E402

#: the small files that ship in resources/ and that prep/0 copies to where the code reads them
SHIPPED = {p.name for p in locations.RESOURCES.rglob("*") if p.is_file()}


def _reason(paths):
    """The reason to skip, or None when every path exists."""
    missing = [Path(p) for p in paths if not Path(p).exists()]
    if not missing:
        return None
    names = [str(p.relative_to(locations.REPO)) if p.is_relative_to(locations.REPO) else str(p) for p in missing]
    listed = ", ".join(names[:2]) + (f" and {len(names) - 2} more" if len(names) > 2 else "")
    hint = " (run prep/0_install_resources.py)" if all(p.name in SHIPPED for p in missing) else ""
    return f"needs {listed}{hint}"


def needs(*paths):
    """Decorator for a test that reads these files."""
    reason = _reason(paths)
    return pytest.mark.skipif(reason is not None, reason=reason or "")


def skip_without(*paths):
    """The same check as a call, for a fixture or for a module that reads the files when it is imported."""
    __tracebackhide__ = True     # so that pytest reports the skip at the test file
    reason = _reason(paths)
    if reason:
        pytest.skip(reason, allow_module_level=True)
