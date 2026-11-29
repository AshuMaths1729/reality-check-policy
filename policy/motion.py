import numpy as np
from scipy.spatial.transform import Rotation

HOME = np.array([-2.932028,-1.278959,-2.076159,-1.365526,1.570474,.615173307])
P = np.array([[0,0,.3677],[0,0,.3677],[-.17242436,-.03667248,.9544932],
              [.41015412,-.09081075,.83337756],[.52737799,-.06587871,.83238811],
              [.52644465,-.06611563,.71584209]])
A = np.array([[0,0,1],[.20803411,-.97812157,0],[.20803411,-.97812157,0],
              [.20803411,-.97812157,0],[.97808824,.20802702,-.00825571],[-.00800804,-.00203274,-.99996587]])
TIP = np.array([.52539240,-.06638273,.58444658])
R0 = np.array([[-.99988473,.01289932,-.00800804],[.01291598,.99991452,-.00203274],[.00798113,-.00213594,-.99996587]])
LIM = np.array([6.28,6.28,2.78,6.28,6.28,6.28])


def fk(q):
    r,t = np.eye(3),np.zeros(3)
    ax, org = [], []
    for axis,p,rot in zip(A,P,Rotation.from_rotvec(A*(q-HOME)[:,None]).as_matrix()):
        ax.append(r @ axis)
        org.append(t+r@p)
        t = t+r@(p-rot@p)
        r = r@rot
    x = t+r@TIP
    return x, r@R0, np.concatenate([np.cross(ax, x-org).T,np.array(ax).T])


def ik(q, x, r):
    q = q.copy()
    for _ in range(45):
        p, rot, j = fk(q)
        er = Rotation.from_matrix(r@rot.T).as_rotvec()
        err = np.r_[x-p,er]
        if np.linalg.norm(err[:3]) < .0003 and np.linalg.norm(er)<.002:
            break
        dq = np.linalg.solve(j.T@j+.00015*np.eye(6),j.T@err)
        q = np.clip(q + dq/max(1,np.max(np.abs(dq))/.19), -LIM,LIM)
    return q


def rz(a):
    return Rotation.from_rotvec([0,0,a]).as_matrix()


SCAN = ik(HOME,np.array([.685,-.175,.65]),R0)
