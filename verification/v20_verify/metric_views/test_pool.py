"""Analytical counterexamples using no camera, labels or package paths."""
from collections import Counter
from test_charts import visit, angular, np, refusal, metre
from geometry_v11.v20.metric_views import consensus


def run():
    vs = [visit(17., 780.), visit(40., 1260., True), visit(66., 1950.)]
    charts, aspect, cov = angular.adjust(vs, True)
    stats = Counter()
    # Large within-plane spread, no contaminating global metric information.
    obs = vs[0].packet.samples
    obs.code[:9] += np.linspace(-1.5, 1.5, 9)
    refusal(lambda: metre.absolute(vs, charts, aspect, cov), "q6_shape_conflict")
    local, shared, bad = consensus.scales(vs, charts, aspect, cov, stats)
    assert len(local) == 3 and not bad and stats["face_refused_q6_shape_conflict"] == 1
    assert abs(np.exp(shared)-151.) < 1.e-7
    # No measurement in visit 0: no substitution for it. With 2 good
    # visits the other poses can still support one another's scale.
    obs.code[9:] += 5.
    local, _, bad = consensus.scales(vs, charts, aspect, cov, stats)
    assert set(local) == {1, 2} and bad == {0: "optical_parallax_conflict"}
    vs[1].packet.samples.code += 6.
    refusal(lambda: consensus.scales(vs, charts, aspect, cov, stats), "not_two_rulers")
    print("PASS failed face, failed view, no metric substitution")


if __name__ == "__main__":
    run()
