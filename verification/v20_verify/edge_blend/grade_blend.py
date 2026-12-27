"""Check the optical inputs before allowing the original independent score."""

from argparse import ArgumentParser
from inspect_edges import sources, HERE
from importlib.util import spec_from_file_location, module_from_spec

spec = spec_from_file_location("public_slide_grade", HERE.parent / "translation/verify.py")
verify = module_from_spec(spec)
spec.loader.exec_module(verify)
if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("output")
    p.add_argument("seal")
    args = p.parse_args()
    verify.score(args.output, args.seal, source_check=sources)
