"""Read and rasterize the actual A3 SVG in RAM, then check a synthetic stereo pair.

Only this drawing check uses PyMuPDF (SVG reader). No sensor or image files.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

from fixture import B, F, cv2, np, obs, diagnose, scene
from check import check, reject

DRAWING = Path(__file__).with_name("PG200_A3_34mm.svg")


def raster():
    import pymupdf

    data = DRAWING.read_bytes()
    root = ET.fromstring(data)
    check((root.get("width"), root.get("height"), root.get("viewBox")) ==
          ("420mm", "297mm", "0 0 420 297"), "A3_not_scaled")
    rects = root.findall(".//*[@id='squares']/{*}rect")
    ink = {tuple(float(p.get(k)) for k in ("x", "y", "width", "height")) for p in rects}
    check(len(rects) == 35 and ink == {(40+34*x, 32+34*y, 34, 34)
          for x in range(10) for y in range(7) if (x+y)%2 == 0}, "square_geometry")
    dot = root.find(".//*[@id='orientation']")
    check(np.allclose([float(dot.get(k)) for k in ("cx", "cy", "r")],
                      [40+.5*34, 32-.46*34, .175*34]), "asymmetric_dot")
    check(root.find(".//*[@id='ruler']/{*}path").get("d") == "M 15 101 V 201", "scale_bar")
    with pymupdf.open(stream=data, filetype="svg") as doc:
        page = doc[0]
        size = np.array([page.rect.width, page.rect.height])*25.4/72.
        check(np.max(abs(size - [420., 297.])) < .05, "drawing_units")
        image = page.get_pixmap(matrix=pymupdf.Matrix(4*25.4/72., 4*25.4/72.),
                                colorspace=pymupdf.csGRAY, alpha=False)
        grey = np.frombuffer(image.samples, np.uint8).reshape(image.height, image.width)
        print("SVG mm", np.round(size, 4), "rendered shape", grey.shape)
        return grey


def project(grey, centre, eye):
    # Map the full page, including margins, ruler, typography and orientation
    # mark. Use 4x subpixel integration only in the small target footprint.
    factor = F/centre[2]
    u, v = 640.+factor*(centre[0]-eye*B), 360.+factor*centre[1]
    yy, xx = np.mgrid[:640,:840].astype("f")
    x = 4.*(210. + (xx/4.+535.-.375-u)/factor)-.5
    y = 4.*(151. + (yy/4.+280.-.375-v)/factor)-.5
    roi = cv2.remap(grey, x.astype("f"), y.astype("f"), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    raw = np.full((720, 1280), 255., "f")
    raw[280:440, 535:745] = cv2.resize(roi, (210, 160), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(25.+raw*(194./255.), (7, 7), .68)


def detect(raw, seed=None):
    if seed is None:
        obs.reject_vga_resize(raw)
        x, y, w, h = cv2.boundingRect(cv2.inRange(raw, 0, 72))
        x, y = x-12, y-12
        roi = raw[y:y+h+24, x:x+w+24]
        ok, p = cv2.findChessboardCornersSB(roi, obs.BOARD, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
        check(ok, "lost_9x6")
        seed = obs.canonical(p+[x, y])
    return obs._detect(raw, seed)


def main():
    grey = raster()
    case, centre = scene(r=3000.)
    rng = np.random.default_rng(102720)
    for eye in (0, 1):
        image = project(grey, centre, eye)
        seed = None
        for index in range(8):
            values = image + rng.normal(0., 1.6, image.shape).astype("f")
            frame = np.clip(np.rint(values), 0, 255).astype("u1")
            seed = detect(frame, None if index in (0, 7) else seed)
            if not eye and not index:
                flipped = seed.reshape(6, 9, 2)[::-1].copy()
                flipped[..., 1] = obs.H-1-flipped[..., 1]
                reject(lambda: obs._marker(frame[::-1].copy(), flipped.reshape(-1, 2)),
                       "missing_or_mirrored_marker")
            case["raw_corners"][index, eye] = seed
    raw = case["raw_corners"].reshape(8, 2, 6, 9, 2)
    pitch = min(np.linalg.norm(np.diff(raw, axis=k), axis=-1).min() for k in (2, 3))
    result = diagnose(**case)
    print("8 left + 8 right native detections, minimum pitch px", round(pitch, 3))
    print("optical centre delta mm", result["channels"]["optical"]["delta_mm"],
          "optical diagnosis", result["channels"]["optical"]["status"], "static RAW", result["geometry"])
    check(pitch >= 12. and abs(result["reference"]["axial_mm"]-centre[2]) < .2, "projected_grid")
    check(not result["verified_metric"], "no_profile")
    print("PASS physical dimensions and direction marker under synthetic projection only")


if __name__ == "__main__":
    main()
