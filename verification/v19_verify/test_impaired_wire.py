"""No camera or socket. Test the exact omission, timing audit and failure accounting."""
import ctypes as ct
from hashlib import sha256
from types import SimpleNamespace
import unittest

import impaired_wire as experiment
from wire_discontinuity import Source, TICK, Local, SLOT, PERIOD, np, compact, osr3_live, mi, cloud_input


from dataclasses import replace

from geometry_v11.v19.session import Receipt
from first_release import prove, Claim, FirstRelease


class ReleaseChecks(unittest.TestCase):
    def setUp(self):
        start = experiment.MASK-4
        self.stamps = [Receipt((99,17,11,5), (start+i)&experiment.MASK,
                               ((1<<64)-3000+i*642512)&((1<<64)-1),
                               100+i, (30+i,70+i)) for i in range(19)]
        seed = self.stamps[7]
        self.past = {s.number:(s.session,s.tick,s.crc) for s in self.stamps}
        self.before = Claim("facets",4,self.stamps[-2],seed,
                           frozenset(x.crc for x in self.stamps[:8]),
                           tuple(x.eyes for x in self.stamps[:8]),False)
        self.now = replace(self.before,stamp=self.stamps[-1],released=True)

    def test_wrap_and_skipped_inside_search(self):
        note=prove(self.before,self.now,self.past)
        self.assertEqual(note["seed_end"],2)
        self.assertEqual(note["challenges"],[12,13])
        self.assertEqual(note["count"],10)
        self.assertNotIn("eyes",note)

    def test_missing_or_unrelated_checkpoint(self):
        for a in (None,replace(self.before,serial=9),replace(self.before,kind="live"),
                  replace(self.before,seed=self.stamps[6]),replace(self.before,released=True)):
            with self.assertRaises(ValueError):
                prove(a,self.now,self.past)

    def test_confirmations_must_be_adjacent(self):
        with self.assertRaisesRegex(ValueError,"consecutive"):
            prove(replace(self.before,stamp=self.stamps[-3]),self.now,self.past)

    def test_replay_of_either_eye(self):
        for eye in ((30,88),(48,70),(47,88),(48,87)):
            b = replace(self.now,stamp=replace(self.now.stamp,eyes=eye))
            with self.assertRaisesRegex(ValueError,"unbound eye"):
                prove(self.before,b,self.past)

    def test_missing_seed_and_bad_authority(self):
        k=self.stamps[3].number
        g,t,c=self.past[k]
        for candidate in (None, ((*g[:3],1),t,c), (g,t,c+30), (g,t+300000,c)):
            bad=self.past.copy()
            if candidate is None:
                del bad[k]
            else:
                bad[k]=candidate
            with self.assertRaises(ValueError):
                prove(self.before,self.now,bad)

    def test_changed_vote_fingerprint(self):
        current=self.stamps[-1]
        bad=self.past|{current.number:(current.session,current.tick,current.crc+44)}
        with self.assertRaisesRegex(ValueError,"changed vote"):
            prove(self.before,self.now,bad)

    def test_hardware_intake_for_both_kinds(self):
        for kind in ("facets","live"):
            ledger=FirstRelease()
            b=self.before
            job=SimpleNamespace(stamp=b.seed,crcs=b.crcs,serial=b.serial)
            probe=SimpleNamespace(guard=object(),eye_keys=b.eyes)
            ledger.auto=SimpleNamespace(preview=probe,preview_id=job,preview_uv=1,serial=b.serial,
                                        live=probe,stamp=b.seed,anchors=b.crcs,votes=1)
            for s in self.stamps:
                frame=dict(frame_id=s.number,certificate={"tick":s.tick},crc32=s.crc,
                           cfg_epoch=99,calib_id=17,generation=11)
                # Let the observer get ahead of the final receiver callback.
                if s!=self.stamps[-1]:
                    ledger.receive(5,frame)
                ledger.auto.recent=[s]
                if s==self.stamps[-2]:
                    ledger.observe(5,frame,dict(state="checking",reason=(
                        "confirming_facets" if kind=="facets" else "confirming")))
                elif s==self.stamps[-1]:
                    ledger.auto.votes=2
                    if kind=="live":
                        ledger.auto.live=SimpleNamespace(fixed=probe,eye_keys=b.eyes+(s.eyes,))
                    ledger.observe(5,frame,dict(state=kind,initial=b.seed.number))
            with self.assertRaisesRegex(ValueError,"missing raw"):
                ledger.verify(5,kind,self.stamps[0].number,self.stamps[-1].number)
            ledger.receive(5,frame)
            proof=ledger.verify(5,kind,self.stamps[0].number,self.stamps[-1].number)
            self.assertEqual(proof["kind"],kind)
            for params in ((5,kind,self.stamps[4].number,13),
                           (6,kind,self.stamps[0].number,13),
                           (5,kind,self.stamps[0].number,14)):
                with self.assertRaises(ValueError):
                    ledger.verify(*params)


class Cases(unittest.TestCase):
    def test_actual_batch_boundary(self):
        for mode in ("OSR2", "OSR3"):
            source = Source(mode)
            spec, grid = source.geom.wire, source.grid
            key = sha256(grid).hexdigest()
            rx = (osr3_live.publisher(spec, grid, key, "iocp") if mode == "OSR3" else
                  compact.publisher(spec, grid, key, "iocp", mode))
            link = Local()
            rx.delivery = cloud_input.Delivery((ct.c_uint8 * cloud_input.LENGTH)(),link)
            cmd = SimpleNamespace(value=experiment.plan_word(1, 22, 3))
            select = experiment.BatchFilter(rx, cmd)
            pointer, owner = rx.address, rx.raw
            data = [source.records(j, 21+j, TICK*(j+1)) for j in range(5)]
            for j, block in enumerate(data):
                block[:,:8].view("<f8")[:,0] = 2+j*PERIOD+np.arange(1-len(block),1)*SLOT[mode]
                # Loss at beginning, middle and end of three different batches.
                width = (256,256,153,257,256)[j]
                cursor = 0
                while cursor < len(block):
                    end = min(cursor+width,len(block))
                    if width == 257:
                        end = 1 if cursor == 0 else min(cursor+256,len(block))
                    batch = block[cursor:end]
                    rx.raw[:batch.nbytes] = memoryview(batch).cast("B")
                    select(len(batch))
                    self.assertEqual(rx.address, pointer)
                    self.assertIs(rx.raw, owner)
                    self.assertEqual(bytes(owner[:batch.nbytes]),batch.tobytes())
                    cursor = end
            self.assertEqual(select.log, [(1,22,256),(1,23,256),(1,24,256)])
            self.assertEqual(rx.dec.counts["complete"],2)
            self.assertEqual(rx.dec.counts["incomplete"],3)
            self.assertEqual(rx.dec.counts["capture_gap"],1)
            self.assertEqual([e[5]["frame_id"] for e in link.data if e[0]=="frame"],[21,25])
            del rx, select

    def replay(self, n=3, first=100, *, interrupted=False, stopped=False):
        c = experiment.Campaign(SimpleNamespace(value=0), (n,), 8)
        def feed(k, gen, state):
            seq = (k+first)&experiment.MASK
            t = 2.+k*PERIOD
            c.receipt(gen,dict(frame_id=seq,seconds=t,certificate=dict(tick=(k+1)*TICK)))
            c.record(gen,seq,state,t+.011)
        for k in range(22):
            feed(k,1,"waiting" if k<10 else "facets")
        begin = c.events[0]["first"]
        end = 22+n
        self.assertEqual(begin,(first+22)&experiment.MASK)
        log = [(1,(begin+k)&experiment.MASK,256) for k in range(n)]
        for k in range(21):
            new = interrupted and k>=5
            changed = k-(5 if new else 0)
            state = "facets" if changed>=9 and not stopped else "discovering"
            feed(k+end,2+int(new),state)
        return c, log

    def test_prefix_retains_failed_and_unobserved_cases(self):
        for key in ("model_intact", "unobserved", "preexisting_withdrawal"):
            c,log=self.replay()
            mark=c.events[0]["first"]-1
            if key=="preexisting_withdrawal":
                c.decisions[mark]=(*c.decisions[mark][:2],"waiting")
            elif key=="unobserved":
                del c.decisions[mark]
            row=c.score(log)["summary"]["facets"]
            self.assertEqual(row["prefix"],{key:1})
            self.assertEqual((row["total"],row["recovered"]),(1,1))
            for fld in ("intact_isolated","intact_recovered","intact_within_500ms"):
                self.assertEqual(row[fld],int(key=="model_intact"))

    def test_timer_uses_first_complete_exposure(self):
        for n in experiment.SIZES:
            c, log = self.replay(n, first=experiment.MASK-23)
            score = c.score(log)
            r, = score["trials"]
            self.assertTrue(score["completed"] and r["isolated"] and r["recovered"])
            self.assertEqual(r["fresh_inputs"],10)
            self.assertAlmostEqual(r["first_rx_to_decision_ms"], 9000.*PERIOD+11., places=3)
            self.assertAlmostEqual(r["previous_rx_to_decision_ms"], 1000.*(10+n)*PERIOD+11., places=3)
            self.assertNotIn("live", score["summary"])

    def test_failed_trials_remain_in_total(self):
        for interrupted, stopped, reason in ((True,False,"interrupted_during_acquisition"),
                                             (False,True,"interrupted_at_end")):
            c, log = self.replay(interrupted=interrupted,stopped=stopped)
            s = c.score(log)
            self.assertEqual(s["summary"]["facets"]["total"],1)
            self.assertEqual(s["summary"]["facets"]["recovered"],0)
            self.assertEqual(s["trials"][0]["status"],reason)
        c, log = self.replay()
        self.assertEqual(c.score(log[:-1])["trials"][0]["status"],"incomplete_injection")
        del c.frames[121]
        del c.decisions[121]
        self.assertEqual(c.score(log)["trials"][0]["status"],"overlap_with_other_loss")

    def test_early_reuse_and_bad_omission(self):
        c, log = self.replay()
        with self.assertRaises(ValueError):
            c.score(log+log[:1])
        c.decisions[125] = (2, c.frames[125][1]+.01,"facets")
        with self.assertRaisesRegex(ValueError, "early publication"):
            c.score(log)
        with self.assertRaises(ValueError):
            experiment.plan_word(1, 0, 4)

    def test_discontinuity_just_before_the_first_omission(self):
        for anomaly in ("gap", "tick", "reset", "time"):
            c, log = self.replay()
            g, t, tick = c.frames[119]
            if anomaly == "gap":
                del c.frames[119]
                del c.decisions[119]
            elif anomaly == "reset":
                c.frames[119] = (0, t, tick)
                del c.decisions[119]
            elif anomaly == "time":
                c.frames[119] = (g, t-PERIOD*2, tick)
            else:
                c.frames[119] = (g, t, tick+TICK)
            r = c.score(log)["trials"][0]
            self.assertEqual(r["status"],"interrupted_while_arming")
            self.assertFalse(r["isolated"])

    def test_span_is_not_a_count_and_rx_time_cannot_reverse(self):
        c, log = self.replay()
        del c.frames[128]
        del c.decisions[128]
        with self.assertRaisesRegex(ValueError, "early publication"):
            c.score(log)
        c, log = self.replay()
        g, t, tick = c.frames[128]
        c.frames[128] = (g, t-PERIOD*2, tick)
        r = c.score(log)["trials"][0]
        self.assertEqual(r["status"],"non_increasing_receive_clock")
        self.assertFalse(r["recovered"])

    def test_no_stable_observation_no_request(self):
        c = experiment.Campaign(SimpleNamespace(value=0), (1,2), 4)
        for k in range(100):
            c.record(0,k,"pose",1.)
        self.assertEqual(c.command.value,0)
        self.assertFalse(c.done.is_set())


if __name__ == "__main__":
    unittest.main()
