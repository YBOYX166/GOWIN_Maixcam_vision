"""Print local-only PG200 range diagnostics; never install a profile or access hardware."""
import argparse
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "software" / "host_pc"))

import cv2
cv2.setNumThreads(1)

from geometry_v11.v20.calibration import range_audit


def print_summary(result):
    print(result["input_source"], result["status"], result["flags"])
    print("slot    L_rms      Zmed       d0    raw_Rx    ideal_d     Q4_d    Q4_dy   Q4_d_P95abs")
    for view in result["per_pose"]:
        s = view["stats"]
        medians = [s[k]["median"] for k in ("axial_left_rect_mm", "expected_d_px", "raw_right_dx_px",
                   "ideal_d_error_px", "q4_d_error_px", "q4_dy_px")]
        print(f'{view["slot"]:4d}', *(f'{x:9.4f}' for x in (
            view["left_only"]["rms_px"], *medians, s["q4_d_error_px"]["p95_abs"])))
    print("Zmed is a left-only, card-based axial estimate in mm. d0 is predicted disparity.")
    print("Errors in px, signed observed minus projected. No independent metric verification.")
    print("sensitivity", json.dumps(result["sensitivity"], allow_nan=False))
    print("diagnostic fit", json.dumps(result["decomposition"], allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="one reviewed local calibration run")
    parser.add_argument("review_sha256", help="independent review.json digest, not training.json")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--simulated", action="store_true", help="synthetic receipts only")
    mode.add_argument("--approved-local-field", action="store_true",
                      help="operator confirms separately approved local BOOT/MODE-bound corner records")
    parser.add_argument("--json", action="store_true", help="full aggregate metrics")
    parser.add_argument("--corners", action="store_true", help="include 216 corner diagnostics in local JSON")
    args = parser.parse_args()
    try:
        result = range_audit.audit_review(args.run, args.review_sha256, simulated=args.simulated,
                                          corners=args.corners)
    except (ValueError, TypeError, KeyError, FileNotFoundError, cv2.error) as error:
        parser.exit(2, f"Invalid calibration evidence: {error}\n")
    if args.json or args.corners:
        print(json.dumps(result, allow_nan=False))
    else:
        print_summary(result)
    return 0 if result["status"] == "no_large_signature_observed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
