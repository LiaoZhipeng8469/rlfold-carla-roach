import cv2
import numpy as np
import math
import os
import copy
from shapely.geometry import Polygon


IOU_THRESH=0.4
LANE_IOU_THRESH=0.1


class_names={0:'car',1:'pedestrian'}
cls_color={'unknow':[128, 0, 0],
           'car':[64, 128, 0],
           'pedestrian':[0, 64, 128],}

real_size =   {'red_light':[0.2,0.5],
               'yellow_light':[0.2,0.5],
               'green_light':[0.2,0.5],
               'person':[1.7,0.5],
               'vehicle':[2, 1.65]}

# real_size =   {'R':[0.2,0.5],
#                'Y':[0.2,0.5],
#                'G':[0.2,0.5],
#                'Psn':[1.7,0.5],
#                'Car':[2, 1.65]}


# 相机参数
image_width = 716
image_height = 416
fov_horizontal = 70   # 水平视场角（度）
fov_vertical = 40     # 垂直视场角（度）

fov_h_rad = math.radians(fov_horizontal)
fov_v_rad = math.radians(fov_vertical)

# 计算焦距
fx = image_width / (2 * math.tan(fov_h_rad / 2))
fy = image_height / (2 * math.tan(fov_v_rad / 2))

# 图像中心点
cx = image_width / 2
cy = image_height / 2

OBJ_CONFIRM_THRESH = 3
IN_FRONT_DIS_THRESH = 1. # for overtake
OVERTAKE_THRESH = 30


def compute_Poly_IOU(polygon_a, polygon_b):
    la=len(polygon_a)
    polygon_a = Polygon(np.array(polygon_a).reshape((la, 2)))
    lb=len(polygon_b)
    polygon_b = Polygon(np.array(polygon_b).reshape((lb, 2)))
    # 计算两个多边形的交集
    intersection = polygon_a.intersection(polygon_b)
    # 计算两个多边形的并集
    union = polygon_a.union(polygon_b)
    # 计算交并比
    iou = intersection.area / union.area
    return iou

def points2poly(pts,x_offset=1):
    
    # length=len(pts)
    # lft=[]
    # rgt=[]
    # for i in range(length):
    #     i0=i
    #     i1=length-1-i
    #     pt0=[pts[i0][0]-x_offset,pts[i0][1]]
    #     pt1=[pts[i1][0]+x_offset,pts[i1][1]]
    #     lft.append(pt0)
    #     rgt.append(pt1)
    lft=copy.deepcopy(pts)
    lft[:,0]-=x_offset
    rgt=copy.deepcopy(np.flip(pts,0))
    rgt[:,0]+=x_offset

    poly_pts= lft.tolist()+rgt.tolist()       
    return poly_pts

def compute_IOU(b1, b2):
    left_column_max = max(b1[0], b2[0])
    right_column_min = min(b1[2], b2[2])
    up_row_max = max(b1[1], b2[1])
    down_row_min = min(b1[3], b2[3])

    if left_column_max >= right_column_min or down_row_min <= up_row_max:
        return 0
    else:
        A1 = (b1[2]-b1[0])*(b1[3]-b1[1])
        A2 =(b2[2]-b2[0])*(b2[3]-b2[1])
        A_cross = (down_row_min - up_row_max) *  (right_column_min - left_column_max)
        return A_cross / A1

class TrackOBJ:
    def __init__(self, id, box, ev_loc, ev_yaw, label='unKnow'):
        self.id=id
        self.confirm_cnt=1
        self.confirm=False
        self.lost_cnt=0
        self.box=box
        self.update_flag=True
        self.label = label
        self.label_cnt = 0

        self.need_overteak_judge=True
        self.over_take_cnt=0
        self.over_take_flag = False

        self.estimate_position(ev_loc, ev_yaw)
        
    def estimate_position(self,ev_loc, ev_yaw):
        x1,y1,x2,y2 = self.box

        u_center = (x1+x2) / 2.
        v_center = (y1+y2) / 2.
        bbox_height = y2-y1
        bbox_width = x2-x1

        W_real,H_real = real_size[self.label]

        # Z_height = (H_real * fy) / bbox_height  # detect height may not be correct            
        Z_width = (W_real * fx) / bbox_width
        Z_cam = min(Z_width, 15)

        X_cam = (u_center - cx) * Z_cam / fx
        X_cam = (cx-u_center) * Z_cam / fx
        Y_cam = (v_center - cy) * Z_cam / fy

        # print(X,Y,Z)

        # cam_position = np.array(ev_loc)  # 单位：米
        # yaw = np.radians(ev_yaw)
        # point_cam = np.array([X_cam, Z_cam])

        # cos_yaw = np.cos(yaw)
        # sin_yaw = np.sin(yaw)

        # R = np.array([
        #     [cos_yaw, -sin_yaw],
        #     [sin_yaw,  cos_yaw]])

        # # R = R.T  # 或 np.linalg.inv(R)
        # point_world_rotated = R.dot(point_cam)
        # point_world = point_world_rotated + cam_position

        # self.wd_pos = [point_world[0], point_world[1]]

        theta = math.radians(-ev_yaw)
        cos_theta = math.cos(theta)
        sin_theta = math.sin(theta)

        
        X = Z_cam * cos_theta - X_cam * sin_theta + ev_loc[0]
        Y = Z_cam * sin_theta + X_cam * cos_theta + ev_loc[1]
        self.wd_pos = [X, Y]

        self.wd_yaw = ev_yaw

        # judge if obj is in front of the vehicle to make overtake maneuver
        if self.need_overteak_judge:
            if abs(Z_cam)<IN_FRONT_DIS_THRESH:
                self.over_take_cnt+=1
            else:
                self.over_take_cnt = max(self.over_take_cnt-1,0)
            
            if self.over_take_cnt>=OVERTAKE_THRESH:
                self.over_take_flag = True

    def disable_overtake(self):
        self.need_overteak_judge = False
        self.over_take_flag = False
        self.over_take_cnt=0

    def update(self,box,ev_loc, ev_yaw):
        self.update_flag=True
        self.box=box
        self.confirm_cnt+=1
        self.lost_cnt=0
        if self.confirm_cnt >= OBJ_CONFIRM_THRESH:
            self.confirm=True
        self.estimate_position(ev_loc, ev_yaw)

    def lost(self,lst_thresh=3):
        self.lost_cnt+=1
        if self.lost_cnt>=lst_thresh:
            return True
        return False

class SpatialPosTck():
    def __init__(self, width,height):
        super(SpatialPosTck, self).__init__()

        self.tck_objs = []
        self.tck_id = 0
        self.mobjs = []
        self.w = width
        self.h = height
    
    def update(self, prediction, ev_loc, ev_yaw):
        # lanes=prediction['lanes'][0]
        # boxes = prediction['boxes'][0]
        self.mobjs = prediction
        self.update_track_obj(ev_loc, ev_yaw)

            
    def update_track_obj(self,ev_loc, ev_yaw):
        for idx, info in enumerate(self.mobjs):
            label = info['label']
            x1,y1,x2,y2 = info['box']
            cbox=[x1,y1,x2,y2]

            match_flag = False
            # find match obj and update it
            for tck in self.tck_objs:
                iou = compute_IOU(tck.box, cbox)
                # print("iou: ", iou)
                if iou > IOU_THRESH:
                    if label == tck.label:
                        match_flag = True
                        tck.update(cbox, ev_loc, ev_yaw)
            # if there are no match obj, add new one
            if not match_flag:
                tmp_tck = TrackOBJ(self.tck_id, cbox,ev_loc, ev_yaw,label=label)
                self.tck_id += 1
                self.tck_objs.append(tmp_tck)
                # print(TrackID)

        for tck in self.tck_objs:
            # set update_flag false and delete obj if lstcnt reach thresh
            if not tck.update_flag:
                if tck.lost():
                    self.tck_objs.remove(tck)
                    continue
            tck.update_flag = False

    def get_tck_obj(self):
        return self.tck_objs

        
    


