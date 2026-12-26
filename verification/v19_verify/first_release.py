"""Independent first-publication check in the receive-only loss experiment.

Never called by the station. The inputs are scalar frame identities and the
immutable fingerprints already held by its solver, not any inferred lengths.
No per-eye fingerprint is written to the diagnostic file.
"""
from dataclasses import dataclass

from dev_roll import require
from geometry_v11.studio import cadence


MASK = (1<<32)-1
CLOCK_MASK = (1<<64)-1


@dataclass(frozen=True)
class Claim:
    kind: str
    serial: int
    stamp: object
    seed: object
    crcs: frozenset
    eyes: tuple
    released: bool


def claim(auto, gen, frame, solid):
    state = solid["state"]
    if state not in ("facets", "live", "checking"):
        return None
    facet = state=="facets" or (state=="checking" and solid.get("reason")=="confirming_facets")
    metric = state=="live" or (state=="checking" and solid.get("reason") in ("confirming","settling"))
    if not (facet or metric):
        return None
    live = state!="checking"
    if facet:
        probe, job = auto.preview, auto.preview_id
        require(probe is not None and job is not None and job.serial==auto.serial
                and auto.preview_uv is not None and probe.guard is not None, "unverified open vote")
        # Post-loss releases cannot borrow from a renewal of an old segment.
        eyes, seed, crcs = tuple(probe.eye_keys), job.stamp, job.crcs
    else:
        require(auto.live is not None and auto.stamp is not None and auto.votes >= 1+int(live),
                "unverified static vote")
        # A Follow appends one optical key after the first successful live vote.
        original = getattr(auto.live, "fixed", auto.live)
        eyes, seed, crcs = tuple(original.eye_keys), auto.stamp, auto.anchors
    now = auto.recent[-1]
    require(now.number==frame["frame_id"] and now.tick==frame["certificate"]["tick"]
            and now.crc==frame["crc32"] and now.session==seed.session and now.session[-1]==gen,
            "wrong observed frame")
    if live:
        require(solid.get("initial")==seed.number, "wrong release origin")
    return Claim("facets" if facet else "live", auto.serial, now, seed, frozenset(crcs), eyes, live)


def prove(first, last, delivered):
    require(first is not None and last is not None and not first.released and last.released
            and first.kind==last.kind and first.serial==last.serial and first.seed==last.seed
            and first.eyes==last.eyes and first.crcs==last.crcs, "votes have different origins")
    a,b,s = first.stamp, last.stamp, last.seed
    step=(a.number-s.number)&MASK
    require(a.session==b.session==s.session and step and ((b.number-a.number)&MASK)==1 and
            cadence.interval((b.tick-a.tick)&CLOCK_MASK,1,42)
            and cadence.interval((a.tick-s.tick)&CLOCK_MASK,step,42), "votes not consecutive")
    keys=last.eyes+(a.eyes,b.eyes)
    require(len(keys)==10 and keys[7]==s.eyes and all(len(pair)==2 for pair in keys)
            and all(len(set(eye))==10 for eye in zip(*keys)), "repeated or unbound eye")
    numbers=[(s.number+j)&MASK for j in range(-7,1)]+[a.number,b.number]
    require(len(set(numbers))==10 and all(k in delivered for k in numbers), "missing raw witness")
    rows=[delivered[k] for k in numbers]
    require(all(g==s.session for g,_,_ in rows) and
            {crc for _,_,crc in rows[:8]}==last.crcs and len({crc for _,_,crc in rows})==10
            and all(cadence.interval((rows[i][1]-rows[i-1][1])&CLOCK_MASK,1,42)
                    for i in range(1,8)), "broken origin")
    for row, stamp in zip(rows[7:],(s,a,b),strict=True):
        require(row==(stamp.session,stamp.tick,stamp.crc), "changed vote")
    return dict(kind=last.kind, generation=int(s.session[-1]), first=numbers[0],
                seed_end=s.number, challenges=[a.number,b.number],
                count=10, both_eyes_distinct=True, same_origin=True)


class FirstRelease:
    """Observe only the first fully checked publication per state per RX generation."""
    def __init__(self):
        self.delivered, self.confirmed = {}, {}
        self.previous = self.auto = None

    def receive(self, gen, frame):
        session=(frame["cfg_epoch"],frame["calib_id"],frame["generation"],gen)
        self.delivered[frame["frame_id"]]=(session,frame["certificate"]["tick"],frame["crc32"])

    def observe(self, gen, frame, solid):
        state = solid["state"]
        key = gen,state
        previous, self.previous = self.previous, None
        if state=="checking":
            self.previous = claim(self.auto,gen,frame,solid)
        elif state in ("facets","live") and key not in self.confirmed:
            # The receiver can publish its ring entry before on_frame
            # has finished. Freeze scalar claims now, reconcile on join.
            self.confirmed[key]=(previous,claim(self.auto,gen,frame,solid))

    def verify(self, gen, kind, start, stop):
        votes=self.confirmed.get((gen,kind))
        require(votes is not None, "missing confirmation pair")
        result=prove(*votes,self.delivered)
        require(result["generation"]==gen
                and ((result["first"]-start)&MASK)<=((stop-start)&MASK)
                and result["challenges"][1]==stop, "not the first post-loss confirmation")
        return result
