import os, sys
sys.path.insert(0, os.path.dirname(os.environ["EVAL_FIXTURE"]))
from check_lib import changed, finish, hidden_unittests

finish(changed("README.md", "sample/march.csv", "tests/test_ledger.py") + hidden_unittests())
