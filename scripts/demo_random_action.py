"""Workspace root entrypoint for dexmimicgen random-action demo.

Delegates to the upstream script located at dexmimicgen/scripts/demo_random_action.py,
so users can run:

    python scripts/demo_random_action.py --env TwoArmThreadingDexHands --render
"""

import os
import runpy
import sys


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sys.path.insert(0, os.path.join(repo_root, "robosuite"))
    sys.path.insert(0, os.path.join(repo_root, "dexmimicgen"))
    target = os.path.join(repo_root, "dexmimicgen", "scripts", "demo_random_action.py")
    runpy.run_path(target, run_name="__main__")


if __name__ == "__main__":
    main()
