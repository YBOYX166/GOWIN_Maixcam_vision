"""Byte-exact Dim42 candidate. Input and output are {Guard42 src filename: bytes}."""
import hashlib
import json

VERSION = "dim42-v1"
PARENT = "osr2_guard42_20261226_124022_957014_s1"
PARENT_DIGEST = "04593a70cc53dda7c76875f5aeea315b95a623f56131d8d4c11bd0a39b1fab57"
METER = "contest_path_v9.v"
CTRL = "ov5640_dual_init_sync.v"
CHANGED = (METER, CTRL)

# Preserve the complete legacy ramp, including its 248 cap after multiplying
# any lower gain by 1.5. A global MAX_GAIN=372 change would skip that boundary.
_EDITS = {
    METER: (
        (b"    wire grow=exposure<LIMIT || gain<MAX_GAIN;",
         b"""    // Dim42: one additional paired step from the old dark ceiling only.
    wire dim42_rung=dark && exposure==LIMIT && gain==MAX_GAIN;
    wire grow=exposure<LIMIT || gain<MAX_GAIN || dim42_rung;"""),
        (b"                        else next_g<=g_up>MAX_GAIN ? MAX_GAIN:g_up[9:0];",
         b"""                        else if(dim42_rung)next_g<=10'd372;
                        else next_g<=g_up>MAX_GAIN ? MAX_GAIN:g_up[9:0];"""),
        (b"                    end else if(gain>16)next_g<=g_dn<16 ? 10'd16:g_dn;",
         b"""                    end else if(gain==10'd372)next_g<=MAX_GAIN;
                    else if(gain>16)next_g<=g_dn<16 ? 10'd16:g_dn;"""),
    ),
    CTRL: (
        (b"                        ev_g>=16 && ev_g<=248) begin",
         b"""                        ((locked_g<=10'd248 && ev_g>=16 && ev_g<=248) ||
                         (locked_e==20'd15680 && ev_e==20'd15680 &&
                          ((locked_g==10'd248 && ev_g==10'd372) ||
                           (locked_g==10'd372 && ev_g==10'd248))))) begin"""),
    ),
}


def hashes(files: dict[str, bytes]) -> dict[str, str]:
    if (type(files) is not dict or
            any(type(n) is not str or type(b) is not bytes for n, b in files.items())):
        raise ValueError("expected a flat source dictionary of immutable bytes")
    return {n: hashlib.sha256(b).hexdigest() for n, b in files.items()}


def digest(files: dict[str, bytes]) -> str:
    body = json.dumps(hashes(files), sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(body).hexdigest()


def transform(files: dict[str, bytes]) -> dict[str, bytes]:
    """Reject any missing, extra, changed or already transformed input. No I/O."""
    if digest(files) != PARENT_DIGEST:
        raise ValueError("Dim42 requires the complete sealed OSR2 Guard42 source set")
    out = dict(files)
    for name, patches in _EDITS.items():
        for before, after in patches:
            if out[name].count(before) != 1:
                raise ValueError("unexpected edit site in " + name)
            out[name] = out[name].replace(before, after)
    if {n for n in files if out[n] != files[n]} != set(CHANGED):
        raise ValueError("unexpected Dim42 delta")
    return out
