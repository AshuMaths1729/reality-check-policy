import cv2
import numpy as np


def descriptor(start,goal):
    b,g,r=cv2.split(start.astype(np.int16))
    cyan=np.uint8((b-r>25)&(g-r>18))
    contours=cv2.findContours(cyan,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:return np.zeros(288)
    x,y,w,h=cv2.boundingRect(max(contours,key=cv2.contourArea))
    if w<12 or h<10:return np.zeros(288)
    region=np.s_[max(0,y-h//2):y+h+3,max(0,x-w//8):x+w+w//8+1]
    change=np.max(cv2.absdiff(start,goal),axis=2)
    gray=cv2.cvtColor(goal,cv2.COLOR_BGR2GRAY)
    mask=(np.ptp(goal,axis=2)<55)&(gray>62)
    return np.r_[cv2.resize(np.clip(change[region].astype(float)-14,0,120)*mask[region],(16,12),interpolation=cv2.INTER_AREA).ravel(),
                 cv2.resize(cyan[region].astype(float),(12,8),interpolation=cv2.INTER_AREA).ravel()]
