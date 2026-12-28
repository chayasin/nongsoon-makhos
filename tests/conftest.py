"""Tests that need the endgame table are skipped, with a hint, until it has been built."""
import os

import pytest

from makhos.engine.tablebase import TABLE_PATH


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    error = call.excinfo and call.excinfo.value
    if isinstance(error, FileNotFoundError) and not os.path.exists(TABLE_PATH) and os.path.basename(TABLE_PATH) in str(error):
        report.outcome = 'skipped'
        report.longrepr = (str(item.path), 0, 'needs the endgame table: python -m makhos.engine.tablebase')
