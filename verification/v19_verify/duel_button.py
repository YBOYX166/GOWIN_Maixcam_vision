"""Compare the deployed static measurement action with the E97 reference arm."""
from geometry_v11.studio import inspection


def solve(frames, cam, maps, initial, baseline):
    result, info = inspection.reconstruct(frames, cam, ())
    no = dict(reason=info.get("combined","no_candidate"))
    return result if result is not None else no, {
        k:info.get(k) for k in ("combined","accelerated","adjusted","route","visibility")}
