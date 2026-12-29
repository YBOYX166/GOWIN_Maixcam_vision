"""Initialize the existing VGA reader before importing the E97 scoring code."""
from argparse import ArgumentParser
from pathlib import Path
import sys

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("method", choices=("static", "lag"))
    parser.add_argument("number")
    parser.add_argument("seal")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"registration"))
    import observations  # Sets the legacy component search path used by grade_views.
    from static_fit import budget, path
    budget()
    if args.method == "lag":
        from lag import grade
        grade("e97", path("e97", args.number).with_suffix(".surface.json"), args.seal)
    else:
        from summary import grade_run
        grade_run("e97", args.number, args.seal)
