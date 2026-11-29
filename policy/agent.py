import base64
import os
import re
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from rc_sdk.policy import Policy
from .motion import HOME,R0,SCAN,fk,ik,rz
from .vision import features,forest,project,unproject,refine_fixture,optional_trees
from .goal import descriptor
from .safety import box_margin,joint_origins,J1_RANGE,J3_RANGE

SEATS={'bolt_m16x50':(.0072,.0035),'bolt_m24x70':(.0072,.086),'bolt_m30x100':(.0072,-.0825),
       'nut_m30':(.07735,.0775),'nut_m24':(.07735,-.0825),'nut_m36':(.07735,-.005),
       'tray':(-.0735,0)}
LENGTH={'bolt_m16x50':.05,'bolt_m24x70':.07,'bolt_m30x100':.10}
THICK={'nut_m24':.019,'nut_m30':.024,'nut_m36':.029,'washer_m33':.005}
CAM_R=R0.T@np.array([[-.01289932,.9207098,.3900347],[-.99991452,-.01271072,-.00306468],[.00213594,-.39004089,.92079506]])
CAM_P=R0.T@np.array([.11100041,.01270935,.06558751])


def wrap(x,period):
    return (x+period/2)%period-period/2


def decode(data):
    return cv2.imdecode(np.frombuffer(base64.b64decode(data),np.uint8),cv2.IMREAD_COLOR)


def goal_seats(start,goal,fix):
    """Look for newly seated neutral-coloured parts against the cyan fixture at HOME."""
    cam=(fk(HOME)[0]+R0@CAM_P,R0@CAM_R)
    def gray_part(im):
        return (np.ptp(im,axis=2)<54)&(im.mean(axis=2)>78)
    gained=gray_part(goal)&~gray_part(start)
    result={}
    for name,local in SEATS.items():
        if name=='tray':continue
        xy=fix[:2]+rz(fix[2])[:2,:2]@local
        u,v=project([*xy,.125],cam)
        if not (5<u<634 and 5<v<354):continue
        y,x=np.ogrid[:360,:640]
        radius=5 if name.startswith('bolt') else 9
        score=gained[(x-u)**2+(y-v)**2<radius**2].mean()
        kind=name.split('_')[0]
        if score>.22 and (kind not in result or result[kind][0]<score):result[kind]=(score,name)
    return {kind:name for kind,(_,name) in result.items()}


class Waypoints:
    def __init__(self,q):
        self.q=q.copy()
        self.seq=[]

    def joint(self,q,grip,hold=0,speed=.026):
        start=self.q.copy()
        if not J1_RANGE[0]+.03<q[0]<J1_RANGE[1]-.03 or not J3_RANGE[0]+.03<q[2]<J3_RANGE[1]-.03:
            raise ValueError("joint safety margin")
        n=max(1,int(np.ceil(max(abs(q-start))/speed)))
        cnt=max(1,int(np.ceil(max(abs(q-start))/.09)))
        points=np.array([joint_origins(s) for s in np.linspace(start,q,cnt+1)])
        if any(box_margin(s)<.016 for s in points):
            raise ValueError("workspace safety margin")
        n=max(n,int(np.ceil(cnt*np.max(np.linalg.norm(np.diff(points[:,-1],axis=0),axis=1))/.015)))
        delta=(q-start)/n
        self.seq.extend([(delta,grip)]*n+[(np.zeros(6),grip)]*hold)
        self.q=q.copy()

    def move(self,pos,rot,grip,hold=0):
        p,r,_=fk(self.q)
        dest=np.array(pos)
        v=Rotation.from_matrix(rot@r.T).as_rotvec()
        n=max(1,int(np.ceil(np.linalg.norm(dest-p)/.045)),int(np.ceil(np.linalg.norm(v)/.18)))
        for k in range(1,n+1):
            a=k/n
            q=ik(self.q,p+a*(dest-p),Rotation.from_rotvec(v*a).as_matrix()@r)
            if np.linalg.norm(fk(q)[0]-(p+a*(dest-p)))>.018:
                raise ValueError("unreachable waypoint")
            self.joint(q,grip,hold if k==n else 0)


class HeuristicPolicy(Policy):
    def load(self):
        with np.load(Path(os.environ.get('RC_WEIGHTS_DIR','/weights'))/'vision.npz',allow_pickle=False) as f:
            self.model=dict(f)
        fine=Path(os.environ.get('RC_WEIGHTS_DIR','/weights'))/'alignment.npz'
        self.align_model=optional_trees(fine,[('align',600,2),('tilt',600,3)])
        side=fine.with_name('goal.npz')
        self.side_model=optional_trees(side,[('seat',576,8)])
        self.episode=None
        self.last=None
        cv2.setNumThreads(1)

    def reset(self,obs):
        self.episode=obs['episode_id'];self.q=HOME.copy();self.last=None;self.cache={}
        self.pending=[];self.attempts=0;self.phase='init';self.probe=None
        self.setdown=None
        self.chosen=None
        self.target_names={};self.counts={}
        self.seat_hint={}
        self.side_hint={}
        if self.side_model and all(k in obs['images'] and k in obs['goal'] for k in ('left','right')):
            ds=[descriptor(decode(obs['images'][k]),decode(obs['goal'][k])) for k in ('left','right')]
            out=forest(self.side_model,'seat',np.concatenate(ds)).reshape(2,4)
            for scores,kind,names in zip(out,('bolt','nut'),(('','bolt_m16x50','bolt_m24x70','bolt_m30x100'),
                                                               ('','nut_m24','nut_m30','nut_m36'))):
                i=int(np.argmax(scores))
                if i and scores[i]>=.65:self.side_hint[kind]=names[i]
        self.home_pair=(decode(obs['images']['wrist']),decode(obs['goal']['wrist']))

    def detect(self,obs):
        img=decode(obs['images']['wrist'])
        ff,cs=features(img)
        if ff is None:return None,[]
        m=self.model
        f=(ff-m['fm'])/m['fs']
        fix=np.r_[1,f,f*f]@m['fw']
        pq=obs['proprio']['ee_quat']
        r=Rotation.from_quat(np.roll(pq,-1)).as_matrix()
        cam=(np.array(obs['proprio']['ee_pos'])+[0,0,.187]+r@CAM_P,r@CAM_R)
        fix=refine_fixture(img,fix,cam)
        if self.home_pair:
            self.seat_hint={**goal_seats(*self.home_pair,fix),**self.side_hint}
            self.home_pair=None
        det=[]
        for uv,desc in cs:
            probs=forest(m,'cls',desc);i=np.argmax(probs[1:])+1
            if probs[i]<.24 or probs[0]>.60:continue
            name=str(m['names'][i]);kind=name.split('_')[0]
            pose=forest(m,kind,desc)
            z=np.clip(pose[2]/100,.002,.16)
            p=unproject(uv+pose[:2],z,cam)
            # Do not move parts that are already sitting inside the fixture.
            local=rz(-fix[2])[:2,:2]@(p[:2]-fix[:2])
            if np.all(np.abs(local)<[.123,.111]) or not (.33<p[0]<1.05 and -.65<p[1]<.32): continue
            if kind=='bolt' and .12<local[0]<.19 and abs(local[1])<.13 and pose[5]<-.40:
                shaft=rz(fix[2])[:,0]*.55;shaft[2]=-.835
                pose[3:6]=shaft
                z=.5*LENGTH[name]*.84+.010
                p=unproject(uv+pose[:2],z,cam)
            elif kind=='bolt' and pose[5]<-.45 and abs(local[0])>.19 and z<.047:
                # Away from the fixture no face supports a leaning bolt.
                pose[5]=.065
                p=unproject(uv+pose[:2],.20*LENGTH[name],cam)
            if kind=='bolt' and self.setdown is not None and self.setdown[0]==name and z<.037:
                _,start,spot=self.setdown
                if np.linalg.norm(p[:2]-spot)<.045 and np.linalg.norm(p[:2]-start)>.040:
                    pose[5]=.065*np.linalg.norm(pose[3:5])
                    p=unproject(uv+pose[:2],.20*LENGTH[name],cam)
            det.append((name,p,pose,probs[i]))
        return fix,det

    def choose(self,text,det,fix):
        requested=[g for g in ('nut','bolt','washer') if g in text]
        if not requested:requested=list(self.seat_hint)
        goals=[g for g in requested if self.counts.get(g,0)<3]
        if 'then' in text or 'first' in text:
            goals.sort(key=lambda g:text.find(g))
        goals.sort(key=lambda g:self.counts.get(g,0))
        for kind in goals:
            parts=[d for d in det if d[0].startswith(kind)]
            if not parts:continue
            explicit=re.search(r'\bm(16|24|30|36)\s+'+kind+r'\b',text)
            commanded=next((n for n in SEATS if explicit and n.startswith(kind+'_m'+explicit[1])),None)
            if kind=='nut' and len(parts)==1:
                name,p,pose,prob=parts[0]
                return (commanded or self.side_hint.get(kind,name),p,pose,prob)
            if kind in self.target_names:parts=[d for d in parts if d[0]==self.target_names[kind]]
            if not parts:continue
            hinted=[d for d in parts if d[0]==self.seat_hint.get(kind)]
            if hinted:parts=hinted
            elif kind=='bolt' and kind in self.side_hint and len(requested)>1:
                continue  # Only the decoy is in view; handle the other goal first.
            for size in ('16','24','30','36'):
                named=[d for d in parts if ('m'+size) in d[0]]
                if ('m'+size) in text and named:parts=named;break
            if kind=='bolt' and len(parts)>1:
                if 'nearer' in text and fix is not None:
                    tray=fix[:2]+rz(fix[2])[:2,:2]@SEATS['tray']
                    parts.sort(key=lambda d:np.linalg.norm(d[1][:2]-tray))
                elif any(s in text for s in ('smaller','shorter')):parts.sort(key=lambda d:(LENGTH[d[0]],-d[-1]))
                elif any(s in text for s in ('longer','larger')):parts.sort(key=lambda d:(-LENGTH[d[0]],-d[-1]))
                else:parts.sort(key=lambda d:-d[-1])
            else:parts.sort(key=lambda d:-d[-1])
            return parts[0]

    def pick_place(self,w,fix,det,tray):
        name,pos,pose,_=det;kind=name.split('_')[0]
        axis=pose[3:6].copy();axis/=max(1e-6,np.linalg.norm(axis))
        goal=fix[:2]+rz(fix[2])[:2,:2]@SEATS['tray' if tray else name]
        yaw=0.; p=pos.copy()
        if kind=='bolt':
            length=LENGTH[name]
            yaw=wrap(np.arctan2(axis[1],axis[0]),np.pi) if abs(axis[2])<.94 else 0.
            p+=(.5*length- (.015 if length<=.05 else .020) if not tray else -.004)*axis
            z=max(.116,p[2]+.084)
            lay=not tray and axis[2]<-.5
            if lay:
                attempt=self.counts.get('bolt',1)
                p=pos-axis*(length*.18)+np.r_[axis[:2]*(.008 if attempt==1 else .003),0.]
                z=max(.138,p[2]+.105)
        else:
            yaw=wrap(.5*np.arctan2(pose[10],pose[9]),np.pi) if pose[8]<.5 else wrap(np.arctan2(pose[7],pose[6])/6-np.pi/2,np.pi/3)
            z=.116
        gr=rz(yaw)@R0
        w.move([*p[:2],.38],gr,1)
        w.move([*p[:2],z+.04],gr,1)
        w.move([*p[:2],z],gr,1,6)
        # Pad reach increases as the fingers close. Raise the palm so the pads skim the table.
        zhold=z+.019 if z<.12 else z
        w.move([*p[:2],zhold],gr,0,18)
        w.move([*p[:2],.36],gr,0,4)
        if kind=='bolt' and lay:
            away=pos[:2]-fix[:2];away/=max(.001,np.linalg.norm(away))
            spot=p[:2]+away*.075
            w.move([*spot,.27],gr,0)
            w.move([*spot,z+.013],gr,0,5)
            w.joint(w.q,1,18)
            w.move([*spot,.36],gr,1)
            self.setdown=(name,pos[:2].copy(),spot.copy())
        elif tray:
            drop=rz(wrap(fix[2]+np.pi/2-yaw,np.pi))@gr if kind=='bolt' else gr
            w.move([*goal,.35],drop,0)
            w.move([*goal,.207],drop,0,5)
            w.joint(w.q,1,18)
            w.move([*goal,.37],drop,1)
        elif kind=='nut':
            if pose[8]<.5:
                # Roll an edge-standing nut flat around the line parallel to its flats.
                edge=.5*np.arctan2(pose[10],pose[9])
                roll_axis=np.array([np.sin(edge),-np.cos(edge),0])
                roll=Rotation.from_rotvec(roll_axis*np.pi/2).as_matrix()
                rot=rz(wrap(fix[2]+np.pi/2-edge,np.pi/3))@roll@gr
            else:
                y0=np.arctan2(pose[7],pose[6])/6
                rot=rz(wrap(fix[2]+np.pi/2-y0,np.pi/3))@gr
            offset=rot@gr.T@(pos-np.r_[p[:2],zhold])
            drop=np.r_[goal,.115+.5*THICK[name]+.005]-offset
            w.move([*drop[:2],.36],rot,0)
            w.move(drop,rot,0,8)
            w.joint(w.q,1,18)
            w.move(drop+[0,0,.15],rot,1)
        else:
            # Map the observed shaft's head direction to vertical and the tool toward the base.
            local=gr.T@axis
            b=np.array([0.,0.,1.])-local[2]*local
            if np.linalg.norm(b)<.12: raise ValueError("vertical bolt requires regrasp")
            b/=np.linalg.norm(b);up=np.array([0.,0.,1.])
            tip=pos-axis*(.60*length)
            for deg in (0,-45,45,90,-90,135,-135,180):
                u=rz(np.deg2rad(deg))[:,0]
                rot=np.column_stack((up,u,np.cross(up,u)))@np.column_stack((local,b,np.cross(local,b))).T
                offset=rot@gr.T@(tip-np.r_[p[:2],zhold])
                drop=np.r_[goal,.115-.010]-offset
                tail=Waypoints(w.q)
                try:
                    tail.move([*goal,.37],gr,0)
                    tail.move([*drop[:2],.32],rot,0)
                    tail.move(drop+[0,0,.064],rot,0,8)
                    split=len(w.seq)+len(tail.seq)
                    tail.move(drop,rot,0,8)
                    tail.joint(tail.q,1,16)
                    tail.move(drop+[0,0,.12],rot,1)
                    tail.move([*goal,.37],gr,1)
                    tail.joint(SCAN,1,12)
                except ValueError:
                    continue
                w.q=tail.q;w.seq+=tail.seq
                self.probe=dict(split=split,drop=drop.copy(),rot=rot.copy(),gr=gr.copy(),goal=goal.copy(),name=name)
                break
            else:
                raise ValueError("no safe insertion path")

    def probe_features(self,obs):
        p=self.probe
        im=cv2.cvtColor(decode(obs['images']['wrist']),cv2.COLOR_BGR2GRAY)
        crop=cv2.resize(im[143:307,253:426],(24,24),interpolation=cv2.INTER_AREA).astype(float)/255
        return np.r_[LENGTH[p['name']],p['rot'].ravel(),p['gr'].ravel(),p['goal'],p['drop'],crop.ravel()]

    def adjust(self,obs):
        p=self.probe
        if self.align_model is None:return self.continuation
        correction=forest(self.align_model,'align',self.probe_features(obs))
        # Regress lateral tip offset at the bore mouth and shaft lean while in hand.
        if not np.all(np.isfinite(correction)) or np.linalg.norm(correction[:2])>.035:
            return self.continuation
        p0,r0,_=fk(self.q);u=r0[:2,2].copy();u/=np.linalg.norm(u)
        basis=np.stack([u,[-u[1],u[0]]],axis=1)
        err=basis@correction[:2]
        w=Waypoints(self.q);drop=p['drop'].copy()
        dz=.064
        rot=r0
        if 'tilt_l' in self.align_model:
            tilt=forest(self.align_model,'tilt',self.probe_features(obs))
            az=basis@np.clip(tilt[1:3],-.16,.16)
            adj=Rotation.from_rotvec([az[1],-az[0],0]).as_matrix()
            tip=np.r_[p['goal']+err,.169+np.clip(tilt[0],-.015,.015)]
            rot=adj@r0
            drop=np.r_[p['goal'],.105]-adj@(tip-p0)
        else:drop[:2]-=np.clip(err,-.022,.022)
        drop[2]-=max(0,LENGTH[p['name']]-.05)*.22
        try:
            w.move(drop+[0,0,dz],rot,0,5)
            w.move(drop,rot,0,8)
            w.joint(w.q,1,16)
            w.move(drop+[0,0,.12],rot,1)
            w.move([*p['goal'],.37],p['gr'],1)
            w.joint(SCAN,1,12)
        except ValueError:
            return self.continuation
        return w.seq

    def act(self,obs):
        if self.episode!=obs['episode_id']:
            self.reset(obs)
        if obs['step'] in self.cache:return self.cache[obs['step']]
        tip,rot,_=fk(self.q)
        actual=np.array(obs['proprio']['ee_pos'])+[0,0,.187]
        if self.phase not in ('init','idle','retreat') and tip[2]<.31 and np.linalg.norm(actual-tip)>.038:
            # Back off rather than keep driving an obstructed wrist toward an open-loop target.
            w=Waypoints(self.q)
            try:w.move(actual+[0,0,.10],rot,1,10)
            except ValueError:w=Waypoints(self.q)
            self.pending=w.seq;self.probe=None;self.phase='retreat'
        if not self.pending:
            w=Waypoints(self.q)
            if self.phase=='init':
                w.joint(SCAN,1,15);self.phase='scan'
            elif self.phase=='align':
                w.seq=self.adjust(obs)
                self.probe=None;self.phase='return'
            elif self.phase=='scan' and self.attempts<6:
                fix,det=self.detect(obs);text=obs['instruction'].lower()
                choice=self.choose(text,det,fix)
                if choice:
                    self.chosen=choice[0].split('_')[0]
                    self.target_names.setdefault(self.chosen,choice[0])
                    self.counts[self.chosen]=self.counts.get(self.chosen,0)+1
                    try:
                        tray='tray' in text and not any(x in text for x in ('hole','pocket','bore'))
                        if 'tray' in text and ('pocket' in text or 'hole' in text) and not ('nearer' in text or 'nearest' in text):
                            tray=self.chosen not in self.seat_hint
                        self.pick_place(w,fix,choice,tray or self.chosen=='washer')
                    except (ValueError,KeyError):
                        w=Waypoints(self.q)
                    self.phase='return'
                    if self.probe:
                        split=self.probe['split']
                        self.continuation=w.seq[split:];w.seq=w.seq[:split];self.phase='align'
                else:self.phase='idle'
                self.attempts+=1
            elif self.phase=='return':
                try:
                    w.joint(SCAN,1,12);self.phase='scan'
                except ValueError:
                    self.phase='idle'
            elif self.phase=='retreat':
                self.phase='idle'
                if np.linalg.norm(actual-tip)<.020 and tip[2]>.26 and self.attempts<5:
                    try:w.joint(SCAN,1,16,speed=.016);self.phase='scan'
                    except ValueError:pass
            self.pending=w.seq or [(np.zeros(6),1)]*16
        size=4 if tip[2]<.26 and self.phase not in ('idle','retreat') else 16
        seq=self.pending[:size];del self.pending[:size]
        self.q+=sum(d for d,g in seq)
        res={'type':'action_chunk','actions':[{'type':'joint_delta','values':d.tolist(),'gripper':float(g)} for d,g in seq]}
        self.cache[obs['step']]=res
        return res
