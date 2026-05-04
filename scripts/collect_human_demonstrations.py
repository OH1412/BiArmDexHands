"""Workspace root wrapper for robosuite human-demonstration collection.

Use this from the repo root so you don't need to call the internal robosuite path.

cd /home/rc_kfs/BiArmDexHands
python scripts/collect_human_demonstrations.py \
  --environment TwoArmThreadingDexHands \
  --controller /home/rc_kfs/BiArmDexHands/robosuite/robosuite/controllers/config/default/composite/basic_direct_gripper_pos_dual.json \
  --device anyteleop

"""

import os
import runpy
import sys


def main():
    repo_root = os.path.abspath(os.path.dirname(__file__))
    # Add package roots so the inner robosuite and dexmimicgen modules can be imported.
    sys.path.insert(0, os.path.abspath(os.path.join(repo_root, "..", "robosuite")))
    sys.path.insert(0, os.path.abspath(os.path.join(repo_root, "..", "dexmimicgen")))

    import dexmimicgen  # noqa: F401

    default_dir = os.path.abspath(os.path.join(repo_root, "..", "data", "demos"))
    os.makedirs(default_dir, exist_ok=True)

    # If the user did not pass a directory, default to repo-root data/demos.
    if not any(arg.startswith("--directory") for arg in sys.argv[1:]):
        sys.argv.extend(["--directory", default_dir])

    # If this wrapper is used for TwoArmThreadingDexHands, ensure the correct default robots.
    env_name = None
    for i, arg in enumerate(sys.argv[1:]):
        if arg == "--environment" and i + 2 <= len(sys.argv[1:]):
            env_name = sys.argv[i + 2]
            break

    if env_name == "TwoArmThreadingDexHands" and not any(arg.startswith("--robots") for arg in sys.argv[1:]):
        sys.argv.extend(["--robots", "PandaDexRH", "PandaDexLH"])

    target = os.path.join(repo_root, "..", "robosuite", "robosuite", "scripts", "collect_human_demonstrations.py")
    runpy.run_path(target, run_name="__main__")


if __name__ == "__main__":
    main()
