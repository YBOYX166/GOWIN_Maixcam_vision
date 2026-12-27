"""Common preconditions for the online and offline surface solver."""


def classify(primary, rescue):
    """Mirror continuous.reconstruct on stored, independently sealed branches.

    'reason' describes the primary observation. A failing secondary
    experiment must never replace the original reason or its veto.
    """
    if primary["model"] is not None:
        if rescue["model"] != primary["model"] or primary["reason"] != "ok":
            raise ValueError("changed_existing_observation")
        return "ok"
    if rescue["model"] is None:
        return primary["reason"]
    if primary["reason"] != "missing_views" or rescue["reason"] != "ok":
        raise ValueError("unexpected_override")
    return "ok"


def eligible(old, b):
    if (
        b is None
        or old["source"] != "measured_floor"
        or old["facets"] == "single_plane_explains_corner"
    ):
        return False
    if old["reason"] == "insufficient_q6_planes":
        # The failed top never becomes eligible. Its replacement uses
        # two separate vertical-plane Q6 fits and no roof depth term.
        return b["method"] == "facets" and old["top"] == "ok"
    return old["reason"] in ("ok", "missing_views")
