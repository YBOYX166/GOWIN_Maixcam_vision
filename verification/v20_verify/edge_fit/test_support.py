"""No recordings. Recompute support and enforce the physical contact constraint."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"turn_witness"))
from laboratory import Rig, np
from geometry_v11.joint import lines
from geometry_v11.v20.edge_fit import Supported, Corner


class Checks(TestCase):
    def fixture(self, blocked=False):
        method = object.__new__(Supported)
        method.ends = lambda: np.array([-130.,55.])
        method.bounds = np.array([-125.,50.])
        methods = [{1:np.array([51.,52.])}, {} if blocked else {1:np.array([51.,51.9])}]
        method._positions = Mock(side_effect=methods)
        method.rib = Mock(return_value=(.4, 9., 15., .016, ()))
        method.pose = Mock(return_value=Mock())
        method.roof = Mock(return_value=100.)
        return method

    def test_rebuild(self):
        method = self.fixture()
        method.start()
        self.assertEqual(method.rib.call_count, 2)
        self.assertEqual(method.roof.call_count, 2)
        for op in (method.roof, method.rib, method.pose):
            np.testing.assert_array_equal(op.call_args_list[0].args[0], [-130.,55.])
            np.testing.assert_array_equal(op.call_args_list[1].args[0], [-130.,51.5])

    def test_reject_disappeared_support(self):
        with self.assertRaisesRegex(ValueError, "unconfirmed_vertical"):
            self.fixture(blocked=True).start()
        method = self.fixture()
        method.rib.side_effect = [method.rib.return_value,ValueError("unsupported_hinge")]
        with self.assertRaisesRegex(ValueError, "unsupported_hinge"):
            method.start()

    def test_one_eye_and_occupancy(self):
        for pair in ([52.,53.5], [49.4,49.6]):
            method = self.fixture()
            method._positions = Mock(return_value={1:np.array(pair)})
            method.start()
            self.assertEqual(method.rib.call_count,1)

    def test_projected_contact(self):
        rig = Rig(291)
        axes = np.array([-rig.g, -rig.x, rig.z])
        initial = np.array([-40.,150.,1920.])+(lines.COEFFICIENTS*rig.sides) @ axes
        model = Corner(initial)
        np.testing.assert_allclose(model.vertices(model.start),initial,rtol=0.,atol=1.e-8)
        for angle in (-.3, .1, .8):
            p = model.start+np.array([4.,-11.,9.,-22.,7.,angle])
            pts = model.vertices(p)
            orientation, spans = lines.basis(pts)
            np.testing.assert_allclose(spans,p[:3])
            np.testing.assert_allclose(orientation @ orientation.T,np.eye(3),atol=1.e-8)
            np.testing.assert_allclose((pts[::2]-initial[0])@rig.g,0.,atol=1.e-8)
        with self.assertRaisesRegex(ValueError, "nonphysical"):
            model.vertices(np.zeros(6))


if __name__ == "__main__":
    main()
