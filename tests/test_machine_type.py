"""Nothing of ours may ask Windows for the machine type: in Python before 3.13.4 that can crash the process (see makhos/__init__.py)."""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, '..', 'engine')
CODE = '''
import sys
asked = []
sys.addaudithook(lambda event, args: asked.append(args) if event == '_wmi.exec_query' else None)
sys.path[:0] = [%r, %r]
import %s
import platform
print(len(asked), platform.machine() != '')
'''


@pytest.mark.skipif(sys.platform != 'win32' or sys.version_info >= (3, 13, 4), reason='only old Python on Windows asks in this way')
@pytest.mark.parametrize('module', ['makhos.engine.alphabeta', 'makhos.learn.teacher', 'check', 'cool_check', 'finders_check'])
def test_nobody_asks_windows(module):
    r = subprocess.run([sys.executable, '-c', CODE % (ENGINE, os.path.join(HERE, '..'), module)], capture_output=True, text=True)
    assert r.stdout.split() == ['0', 'True'], r.stderr
