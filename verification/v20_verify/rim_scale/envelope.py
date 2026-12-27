"""Thin-wall sampling geometry. Synthetic camera rays only, without frame files."""
from math import atan2, degrees

from synthetic import geometry, lines, panels, np
from geometry_v11.v20.rim_scale import surfaces


def width_and_support(cam, wall):
    # In each eye the two verticals should have measurable horizontal
    # separation. Using segment length alone overstates width on oblique views.
    spans = []
    for eye in (0, 1):
        pixels = panels.project(wall, cam, eye)
        for i, j in ((0, 3), (1, 2)):
            v = pixels[i ^ 1]-pixels[i]
            normal = np.array([v[1], -v[0]])/np.linalg.norm(v)
            spans.append(abs((pixels[j]-pixels[i])@normal))
    pixels = surfaces._positions(panels.project(wall, cam), (cam["height"], cam["width"]), False)
    # These are only necessary conditions before any real data is matched.
    enough = (len(pixels) >= 128 and np.ptp(pixels, axis=0).min() >= 12. and
              len(np.unique(pixels//8, axis=0)) >= 10)
    return min(spans), bool(enough)


def visit(hd, ground, heading, thickness):
    # Fixed camera height. Aiming at the same box centre keeps both fields
    # comparable without introducing a resolution-dependent crop.
    pitch = degrees(atan2(305.-128./2., ground))
    cam, _, _, _, points = geometry(hd, depth=thickness, ground_mm=ground,
                                    heading=heading, aim_deg=pitch)
    xys = lines.projection(points, cam)
    assert (xys >= 0.).all() and (xys < np.array([cam["width"], cam["height"]])).all()
    disparity = xys[0, :, 0]-xys[1, :, 0]
    if min(disparity) <= 2. or max(disparity) >= 96.:
        return None
    # Horizontal model axis 2 is the short edge. Its wall has fixed axis 1.
    visible = np.flatnonzero(lines.facing(points, cam)[:, 1])
    if not len(visible):
        return 0., False
    k = int(visible[0])*int(lines.BITS[1])
    return width_and_support(cam, points[k+np.array([0, 1, 5, 4])])


def main():
    print("short edge | sensor | ground | projected min-width, px @15/40/65 | patch possible")
    for short in (49., 120.):
        for hd in (False, True):
            for ground in (500., 1000., 2000., 3000.):
                cases = [visit(hd, ground, a, short) for a in (15., 40., 65.)]
                sizes = ["outside" if x is None else round(float(x[0]), 1) for x in cases]
                eligibility = ["-" if x is None else str(int(x[1])) for x in cases]
                print(int(short), "HD" if hd else "VGA", int(ground), sizes, "".join(eligibility))
                if short == 49. and (ground == 3000. or (not hd and ground == 2000.)):
                    assert all(x is not None and not x[1] for x in cases)
    print("PASS geometric support envelope")


if __name__ == "__main__":
    main()
