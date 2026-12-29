import os, sys
sys.path.insert(0, os.path.dirname(os.environ["EVAL_FIXTURE"]))
from check_lib import changed, finish, hidden_unittests

finish(changed("SPEC.md") + hidden_unittests())
