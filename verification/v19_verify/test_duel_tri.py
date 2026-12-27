"""Check that optical grouping cannot choose members after seeing results."""
from itertools import combinations
import dev_roll as d
from duel_tri import independent


def edge(i, j, vote):
    return dict(i=i, j=j, left_inliers=vote, hull=0.4, right_ncc=0.9)


def test():
    left = [edge(i,j,11) for i,j in combinations([0,1,2],2)]
    right = [edge(i,j,12) for i,j in combinations([2,3,4],2)]
    require = d.require
    require(independent(left[:2])[2] == [], "no transitive links")
    require(independent(left+right)[1:] == (2, [(2,3,4)]), "reused weak matches")
    require(independent(right[::-1]+left)[2] == [(2,3,4)], "order dependency")
    tied = [dict(e, left_inliers=11) for e in right]
    require(independent(left+tied)[2] == [], "ambiguous identity")
    extra = [edge(i,j,12) for i,j in combinations([5,6,7],2)]
    require(len(independent(left+right+extra)[2]) == 2, "independent matches")
    print("PASS independent triples, missing direct links and tied overlaps")


if __name__ == "__main__":
    test()
