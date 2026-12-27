"""Synthetic finite differences for common size and material coordinates."""
import dev_roll as d
from dev_roll import np,require
import print_rigidity as fit
from geometry_v11.optics.projective import Pose
from test_repeat_projection import pose, CAM


def test():
    for swap in (True,False):
        for angle in (-34.,0.,27.):
            src=Pose.read(pose(angle,swapped=swap),CAM)
            order=np.array([2,1,0] if swap else [1,2,0])
            ids=np.array([1,3,2,0] if not swap else [1,5,4,0])
            coords=np.array([[.21,.14],[.42,.69],[.81,.61]])
            xy=fit.image_xy(src,ids,coords)
            check,J,cov=fit.inverse(src,ids,xy)
            require(np.allclose(coords,check) and np.min(np.linalg.eigvalsh(cov))>0,"inverse")
            deriv=fit.pose_update(src,order)
            dt=1.e-6
            for j in range(9):
                def change(t):
                    sizes=src.side[order]*np.exp(t[-3:])
                    model=fit.local_total(src,order,t[:6],sizes)
                    require(np.allclose(model.side[order],sizes),"slipped size")
                    return fit.inverse(model,ids,xy)[0]
                delta=np.eye(9)[j]*dt
                exact=(change(delta)-change(-delta))/(2.*dt)
                require(np.max(abs(exact-J@deriv[:,j]))<2.e-7,"analytic jacobian")
    print("PASS 54 three-pose derivatives, homography inverse, positive covariance, swapped axes")


if __name__=="__main__":
    test()
