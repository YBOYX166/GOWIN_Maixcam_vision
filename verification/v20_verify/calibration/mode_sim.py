"""Y8 engineering challenge. No physical operations and no image files."""
from argparse import ArgumentParser
import ctypes
import json
import os

from test_binding import capture, scenes, cv2, PIN, b, obs
from geometry_v11.v20.calibration import bound_review as model, review, storage


def memory():
    if os.name=="nt":
        data = (ctypes.c_ulonglong*8)()
        data[0] = ctypes.sizeof(data)
        obs.need(ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(data),"memory_api")
        return data[2] / (1024**3)
    return os.sysconf("SC_PAGE_SIZE")*os.sysconf("SC_AVPHYS_PAGES")/(1024**3)


def main(run,op,seal):
    cv2.setNumThreads(1)
    obs.need(memory()>2.5,"postpone_low_ram")
    if op=="capture":
        prior,proof = b.records(run,scenes.CARD,simulated=True)
        obs.need(proof is None or proof.pin==PIN,"wrong_simulator")
        for i in range(len(prior)+1,obs.SLOTS+1):
            obs.need(memory()>2.5,"postpone_low_ram")
            row,proof = capture(i)
            obs.need(b.append(run,scenes.CARD,row,proof,simulated=True)==i,"changed_slots")
            print("Y8 simulation only",i,"x 8 image pairs, corner jitter",round(row.jitter_p95,4),flush=True)
        print("complete synthetic roll",obs.SLOTS*8*5040,"OSH4 packets")
    elif op=="fit":
        print("training_sha256",model.train(run,scenes.CARD,simulated=True))
    else:
        obs.need(bool(seal),"training_digest_required")
        receipt = model.evaluate(run,seal,simulated=True)
        candidate = json.loads(receipt.body)
        entry = candidate["candidate"]
        obs.need(entry["simulated"] and not entry["registered"] and entry["calib_id"]==0 and
                 b.check_candidate(entry)==PIN and review.read(run)==receipt,"changed_review")
        print("review_sha256",receipt.digest)
        print("MODE",entry["sensor_mode"],entry["input_format"],"simulated",entry["simulated"])
        print("baseline_mm",entry["optics"]["baseline_mm"],"stereo_rms",entry["optics"]["rms"])
        print("grid_crc32",hex(entry["hardware"]["GRID_CRC"]))
        print("validation",candidate["validation"])


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("op",choices=("capture","fit","check"))
    p.add_argument("run")
    p.add_argument("--seal")
    main(**vars(p.parse_args()))
