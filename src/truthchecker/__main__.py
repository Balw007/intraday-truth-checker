"""python -m truthchecker"""

import sys

from truthchecker.app.cli import main

sys.exit(main(sys.argv[1:]))
