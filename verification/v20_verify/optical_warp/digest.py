"""Small, reproducible public receipt, excluding local input/output arrays."""
import argparse

from target import HERE, where, fingerprint, read, text, write, require


def compact(label):
    folder = where(label)
    receipt = folder/"measurement.json"
    data = read(receipt)
    require(data["result_sha256"] == fingerprint(folder/"result.json") and
            data["synthetic"] is True and data["physical_fps"] is None and
            data["device"] is False, "verification record")
    result = {}
    for key, item in data["results"].items():
        selected = item["carton"]["visible"] if "carton" in item else item["on_support"]
        row = dict(supported=item["supported"], inverse_residual_px=item["max_inverse_residual_px"],
                   unmatched_used=item["no_support"]["usable"],
                   surface_points=selected["pixels"], usable=selected["usable"],
                   mae_px=selected["px"]["mae"], bias_px=selected["px"]["mean"],
                   abs_p95_px=selected["px"]["abs_p95"],
                   z_median_mm=selected["z_mm"]["median"], z_mape_pct=selected["z_mape_pct"])
        controls = item["sampling_comparison"]
        row["correction_common"] = controls["native"]["shared"]
        row["correction_mae_px"] = {k:v["px"]["mae"] for k, v in controls.items()}
        if "carton" in item:
            row["bounds_xyxy"] = item["carton"]["projected_bounds_xyxy"]
            row["surfaces"] = {}
            for face in ("front", "top", "side"):
                for region, v in item["carton"][face].items():
                    row["surfaces"][face+"_"+region] = [
                        v["pixels"], v["usable"], v.get("px", {}).get("mae")]
        else:
            row["geometric_mae_px"] = {k:v["mae"] for k,v in item["geometric"].items()}
            row["geometric_bias_px"] = {k:v["mean"] for k,v in item["geometric"].items()}
            medians = [tile[-1] for strip in item["spatial_tiles"] for tile in strip]
            row["tile_medians_range_mm"] = [min(medians), max(medians)]
        result[key] = row
    public = {k:data[k] for k in ("synthetic","physical_fps","real_metric_accuracy","device",
              "calibration", "result_sha256", "scorer", "raw_values_exact", "rectified_values_exact",
              "dense_repeat_bytes_exact", "grid","frame_budget")}
    public.update(measurement_sha256=fingerprint(receipt), results=result,
                  face_columns=["pixels","usable","mae_px"],
                  delta_mm={z:{name:entry["delta_mm"]["median"]
                                  for name,entry in paired.items() if isinstance(entry,dict)}
                            for z,paired in data["common"].items()})
    return public


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    blob = text(compact(args.name))
    if args.save:
        write(where(args.name)/"receipt.json", blob)
    print(blob)
