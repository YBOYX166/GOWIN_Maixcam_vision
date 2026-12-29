"""Conservative checks for a rolling light band on differently lit surfaces.

Raw signals are means on the same 6x6 supports as the original motion test.
Change is first minus second. No change to images, Q6, confidence or geometry.
"""
import numpy as np


def peers(delta, hot, votes, reference, group):
    """Cross-check sparse unresolved sites using similar raw brightness.

    A dark aperture and an unsaturated printed face cannot have identical
    responses to the same change in exposure. Use a held-out site only
    when the same row supports it independently. Do not make a correction
    based on a clipping assumption alone.
    """
    if reference is None:
        return votes
    y, x = np.nonzero(votes)
    if not len(y) or len(y) > 2048:
        return votes
    result = votes.copy()
    center = float(np.median(delta[::3, ::3]))
    if abs(center) > 4.:
        return votes
    # Samples in the probe's own region never support its prediction.
    site = reference[y, x]
    change = delta[y, x]
    present = site-change
    origin = hot[y, x].astype(bool)
    floor = (~origin & (np.maximum(site, present) < 6.) & (abs(change) <= 2.))
    mild = origin & (abs(change-center) <= 18.)
    check = np.flatnonzero(floor | mild)
    if not len(check):
        return result
    # Each training cell contains centres with disjoint held-out raw support.
    for part in range(0, len(check), 128):
        which = check[part:part+128]
        yy, xx = y[which], x[which]
        outside = np.arange(12) != group[xx, None]
        others = reference[yy, 3:315].reshape(-1, 12, 26)[:, :, 2:-2]
        diff = delta[yy, 3:315].reshape(-1, 12, 26)[:, :, 2:-2]
        nominal, observed = site[which, None, None], change[which, None, None]
        similar = abs(others-nominal) <= np.maximum(6., .2*nominal)
        agreeing = similar & (abs(diff-observed) <= 4.)
        peers = outside & (agreeing.sum(2) >= 3)
        # A majority of the comparable light levels in each cell must agree.
        peers &= (2*agreeing.sum(2) > similar.sum(2))
        supported = peers.sum(1) >= 2
        # The floor rule may prevent a NEW shadow classification only.
        # Never erase an original motion hit using the floor rule.
        exempt = floor[which] & supported
        signed = (np.median(diff, axis=2)-center)*np.sign(change[which, None]-center)
        coherent = outside & (signed >= 2.5) & (signed <= 18.)
        polls = np.arange(12)
        spread = np.where(coherent, polls, 0).max(1)-np.where(coherent, polls, 12).min(1)
        band = ((coherent.sum(1) >= 6) & (spread >= 6)
                & (signed.min(1) > -2.5))
        exempt |= mild[which] & supported & band
        result[yy[exempt], xx[exempt]] = False
    return result
