"""Verify and optionally run all isolated PDS stages, each in its own guarded job."""
from argparse import ArgumentParser

from io_stage import inspect,check


def fresh(name):
    directory,record=inspect(name)
    allowed={"src","assembly.json","io.vvp","sim.log","ddr_ports.v","link.vh","link.vvp",
             "link.log","link.bin","route.tcl"}
    expected=set(record["sources"])|{"pg200.fdc","nodes.mem"}
    check({p.name for p in directory.iterdir()}==allowed and
          all(p.resolve()==p for p in directory.iterdir()) and
          {p.name for p in (directory/"src").iterdir()}==expected,
          "not a new project, create a separate directory")
    return directory


def chain(name,first,wait,run):
    from io_parts import STEPS,execute,verify
    from io_archive import checkpoint,merge
    check(first in STEPS,"invalid stage")
    start=STEPS.index(first)
    d,m=inspect(name)
    if start:
        verify(d,m,start)
    else:
        fresh(name)
    if not run:
        print("PASS standalone input check. PDS not invoked.")
        return
    for i in range(start,len(STEPS)):
        execute(name,i,wait)
        checkpoint(name,STEPS[i])
    merge(name)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--start",default="map",help="first unstarted stage after a verified checkpoint")
    p.add_argument("--wait-free",type=int,default=0)
    p.add_argument("--route",action="store_true")
    a=p.parse_args()
    check(0<=a.wait_free<=900,"resource timeout")
    chain(a.name,a.start,a.wait_free,a.route)
