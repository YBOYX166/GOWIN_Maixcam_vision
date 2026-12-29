"""Track the actual lifetime of the 24 full payloads, without retaining any.

Emit no images or labels. Never bypass the session, the original commit
validator or its authority checks. The source is analytic, not a sensor.
"""
from argparse import ArgumentParser
import json
from weakref import ref

from qualify import run,check,require,BASES
from packed_camera import ProjectedPayload,np


def reference(a):
    while isinstance(a.base,np.ndarray):
        a=a.base
    return ref(a),a.nbytes


class BookAudit:
    def __init__(self,retain):
        self.retain=retain
        self.owner=None
        self.views=[]
        self.final=None

    def attach(self,book):
        self.source=book
        return self

    def __getattr__(self,key):
        return getattr(self.source,key)

    def add(self,burst,marks,tail,**kw):
        seen=[]
        for frame in burst:
            for field,n in ((frame.pixels,7),(frame.trusted,1)):
                owner,size=reference(field)
                require(size==n*1280*720,"unexpected_layout")
                seen.append((owner,size))
        require(len(seen)==16,"incomplete_watch")
        self.views.append(seen)
        if self.retain and len(self.views)==3:
            # Counterfactual for the old executor argument lifetime.
            # Retain the exact objects, do not allocate synthetic copies.
            self.owner=(burst,marks,tail)
        return self.source.add(burst,marks,tail,**kw)

    def solve(self,*args,**options):
        # Captured after add(), before any joint solver has run.
        self.final=[sum(size for owner,size in record if owner() is not None)
                    for record in self.views]
        try:
            return self.source.solve(*args,**options)
        finally:
            self.owner=None


def execute(name,retain=False):
    audit=BookAudit(retain)
    r=run("turn" if name=="held" else name,overlap=True,hold=name!="turn",
          offload=True,staged=True,packed=True,paced=True,rebin=True,
          camera_factory=ProjectedPayload,audit_book=audit.attach)
    evidence=dict(original_bytes_at_solve=audit.final,
                  sampled_bytes=[sum(n for _,n in record) for record in audit.views],
                  retained_control=retain,assembled_only=True)
    print(json.dumps(dict(walk=r,memory=evidence),allow_nan=False,separators=(",",":")),flush=True)
    result=check(name,r)
    expected=8*1280*720*8 if retain else 0
    require(audit.final==[0,0,expected],"unexpected_owner_lifetime")
    print("CHECK",json.dumps(result,allow_nan=False))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("name",choices=list(BASES))
    cli.add_argument("--retain",action="store_true",help="model old argument ownership")
    execute(**vars(cli.parse_args()))
