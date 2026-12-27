"""Mutation checks for fixed scenarios. No image generation or device."""
import unittest

from qualify import BASES, PLANS, check


def scenario(name="turn"):
    live, history = BASES[name]
    hold = name != "turn"
    n = 576 if hold else 474
    swap, lost = name == "swap", name == "lost"
    positive = not (swap or lost)
    return dict(
        mode="turn" if positive else name, seed=811, hold=hold,
        analytic_only=True, authorized=False, firmware=False, device=False, display=False,
        overlap=True, offload=True, staged=True, packed=True, paced=True, rebin=True,
        live_digest=live, history_digest=history, plan=PLANS[name],
        tracked=n, deliveries=n, motion_error=None, queue=1,
        commands=[(1,27),(2,149 if swap else 147),(3,271)],
        joins=[8]*3, stationary=[True]*3, visit_reason=["ok"]*3,
        retired=[114,221 if lost else 235,n-13],
        observed_by=[144,265,430], ready_by=[144,265,430], solved_late=False,
        continuity=("lost_bidirectional_flow" if swap else "no_foreground" if lost
                    else "consistent_visible_motion_only"),
        decision="unlinked_prints" if swap else "ok", vetoes=["unlinked_prints"] if swap else [],
        eligibility=[True,True,not swap],
        first_joint=430 if positive else None, last_joint=441 if positive else None,
        joint=12 if positive else 0, longest_joint=12 if positive else 0,
        status_counts={"ok":12 if positive else 0, "motion_witness_missing":int(lost),
                       "no_current_measurement":n-(12 if positive else int(lost))},
        mean=41.667, minimum_counts=[40,200,400])


class Qualification(unittest.TestCase):
    def test_positive_conditions(self):
        for key in BASES:
            result = check(key,scenario(key))
            self.assertTrue(result["structure"] and result["callback_rate"])
            self.assertIs(result["ten_consecutive"],True if key in ("turn","held") else None)

    def test_missing_input_proof(self):
        for entry, value in (
            ("live_digest","x"), ("history_digest","x"), ("plan","x"), ("tracked",473),
            ("joins",[8,7,8]), ("solved_late",True), ("authorized",True),
            ("ready_by",[144,265,431]), ("observed_by",[144,265,461]),
            ("retired",[114,235,462]), ("first_joint",429), ("last_joint",461),
            ("longest_joint",13), ("queue",13), ("motion_error","timeout"),
        ):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                check("turn",dict(scenario(),**{entry:value}))

    def test_each_negative_must_be_challenged(self):
        for key in ("swap","lost"):
            for entry,value in (("tracked",0), ("joint",1), ("plan",PLANS["turn"]),
                                ("continuity","consistent_visible_motion_only")):
                with self.subTest(key=key,entry=entry), self.assertRaises(ValueError):
                    check(key,dict(scenario(key),**{entry:value}))
        with self.assertRaisesRegex(ValueError,"untested_loss"):
            check("lost",dict(scenario("lost"),status_counts={"no_current_measurement":576}))

    def test_throughput_and_useful_streak_are_independent(self):
        for x in ([39,205,415],[41,199,410],[40,202,399],[41,205,None]):
            result = check("turn",dict(scenario(),minimum_counts=x))
            self.assertFalse(result["callback_rate"])
            self.assertTrue(result["ten_consecutive"])
        result = check("turn",dict(scenario(),longest_joint=7))
        self.assertFalse(result["ten_consecutive"])
        self.assertTrue(result["callback_rate"])

    def test_isolated_peak_includes_child(self):
        s = dict(scenario(),isolated_identity=True,peak_mib=250,peak_sum_mib=300,
                 identity_usage=dict(launched=True,peak_bytes=50*2**20))
        self.assertTrue(check("turn",s,isolated_identity=True)["structure"])
        with self.assertRaisesRegex(ValueError,"identity_route"):
            check("turn",s)
        for patch in (dict(peak_sum_mib=250),dict(peak_sum_mib=320,peak_mib=270),
                      dict(identity_usage={}),dict(identity_usage=None)):
            with self.assertRaisesRegex(ValueError,"missing_identity_receipt"):
                check("turn",dict(s,**patch),isolated_identity=True)


if __name__ == "__main__":
    unittest.main()
