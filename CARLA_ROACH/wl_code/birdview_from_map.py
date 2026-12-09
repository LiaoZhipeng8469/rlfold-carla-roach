import sys
sys.path.append('/home/why/ws_zhang/carla-roach')

import numpy as np
import json
import cv2
from collections import deque
import os
from scipy.interpolate import interp1d

COLOR_BLACK = (0, 0, 0)
COLOR_RED = (255, 0, 0)
COLOR_GREEN = (0, 255, 0)
COLOR_BLUE = (0, 0, 255)
COLOR_CYAN = (0, 255, 255)
COLOR_MAGENTA = (255, 0, 255)
COLOR_MAGENTA_2 = (255, 140, 255)
COLOR_YELLOW = (255, 255, 0)
COLOR_YELLOW_2 = (160, 160, 0)
COLOR_WHITE = (255, 255, 255)
COLOR_ALUMINIUM_0 = (238, 238, 236)
COLOR_ALUMINIUM_3 = (136, 138, 133)
COLOR_ALUMINIUM_5 = (46, 52, 54)

DTYPE = np.dtype([('t', '<u8'), ('x', '<f4'), ('y', '<f4'), ('w', '<f4'), ('h', '<f4'), ('class_id', 'u1'), ('class_confidence', '<f4'), ('track_id', '<u4'), ('img_name', '<U10')])

def tint(color, factor):
    r, g, b = color
    r = int(r + (255-r) * factor)
    g = int(g + (255-g) * factor)
    b = int(b + (255-b) * factor)
    r = min(r, 255)
    g = min(g, 255)
    b = min(b, 255)
    return (r, g, b)

def resample_points_linear(points, step_size):
    """
    将连续点组成的线重新划分为等距离的点（线性插值）
    :param points: 原始点集，形状为 [N, 2] 或 [N, 3]
    :param step_size: 等距点的间隔（单位与原始坐标相同）
    :return: 等距点集
    """
    # 计算累积距离
    diff = np.diff(points, axis=0)
    segment_lengths = np.linalg.norm(diff, axis=1)
    cumulative_dist = np.insert(np.cumsum(segment_lengths), 0, 0)  # 从0开始
    
    # 生成目标距离数组
    total_length = cumulative_dist[-1]
    num_new_points = int(np.ceil(total_length / step_size))
    target_dist = np.linspace(0, total_length, num_new_points)
    
    # 线性插值
    interp_func = interp1d(cumulative_dist, points, axis=0, kind='linear')
    new_points = interp_func(target_dist)
    
    return new_points

def find_nearest(target_point,point_cloud):
    target_point = np.array(target_point)
    point_cloud = np.array(point_cloud)
    distances = np.linalg.norm(point_cloud - target_point, axis=1)
    nearest_id = int(np.argmin(distances))
    return nearest_id, distances[nearest_id]

def get_rotated_rect_corners(center_x, center_y, width, height, angle):
    half_w = width / 2
    half_h = height / 2
    corners = np.array([
        [-half_w, -half_h],  # 左上
        [half_w, -half_h],   # 右上
        [half_w, half_h],    # 右下
        [-half_w, half_h]    # 左下
    ], dtype=np.float32)

    rotation_matrix = cv2.getRotationMatrix2D(
        center=(0, 0),  # 相对中心点
        angle=angle,
        scale=1.0
    )

    rotated_corners = cv2.transform(
        corners.reshape(1, -1, 2),
        rotation_matrix
    ).squeeze() + np.array([center_x, center_y])

    return rotated_corners.astype(int)

def rot_to_mat(yaw, roll=0, pitch=0):
    roll = np.deg2rad(roll)
    pitch = np.deg2rad(pitch)
    yaw = np.deg2rad(yaw)

    yaw_matrix = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1]
    ])
    pitch_matrix = np.array([
        [np.cos(pitch), 0, -np.sin(pitch)],
        [0, 1, 0],
        [np.sin(pitch), 0, np.cos(pitch)]
    ])
    roll_matrix = np.array([
        [1, 0, 0],
        [0, np.cos(roll), np.sin(roll)],
        [0, -np.sin(roll), np.cos(roll)]
    ])

    rotation_matrix = yaw_matrix.dot(pitch_matrix).dot(roll_matrix)
    return rotation_matrix

def vec_global_to_ref(vec, yaw, roll=0, pitch=0):

    R = rot_to_mat(yaw, roll, pitch)
    np_vec_in_global = np.array([[vec[0]],
                                 [vec[1]],
                                 [vec[2]]])
    np_vec_in_ref = R.T.dot(np_vec_in_global)
    target_vec_in_ref = [np_vec_in_ref[0, 0], np_vec_in_ref[1, 0], np_vec_in_ref[2, 0]]
    return target_vec_in_ref

def euler_from_quaternion(quaternion, axes='sxyz'):
    """
    将四元数 (x, y, z, w) 转换为欧拉角 (roll, pitch, yaw)
    
    参数:
        quaternion: [x, y, z, w]
        axes: 旋转顺序，默认为 'sxyz'（静态坐标系，顺序 X→Y→Z）
    
    返回:
        (roll, pitch, yaw) 弧度制
    """
    q = np.array(quaternion, dtype=np.float64)
    if q.ndim != 1 or q.size != 4:
        raise ValueError("四元数必须是长度为4的数组 [x, y, z, w]")

    # 归一化四元数
    q = q / np.linalg.norm(q)
    x, y, z, w = q

    # 计算旋转矩阵
    matrix = np.array([
        [1 - 2*(y**2 + z**2),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x**2 + z**2),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x**2 + y**2)]
    ])

    # 从旋转矩阵提取欧拉角
    if axes == 'sxyz':
        # 默认顺序：X→Y→Z（roll→pitch→yaw）
        yaw = np.arctan2(matrix[1, 0], matrix[0, 0])
        pitch = np.arctan2(-matrix[2, 0], np.sqrt(matrix[2, 1]**2 + matrix[2, 2]**2))
        roll = np.arctan2(matrix[2, 1], matrix[2, 2])
        return (roll, pitch, yaw)
    else:
        raise NotImplementedError("仅支持 axes='sxyz'")

class BirdviewFmap:
    def __init__(self,
                 map_dir='/home/why/ws_zhang/carla-roach/wl_code/wlc_map',
                 ):
        self.map_dir=map_dir
        with open(os.path.join(map_dir,'wlc_map.json'),'r',encoding='utf-8') as file:
            info = json.load(file)
        # info = json.loads(json_path)
        self.w=info['Width']
        self.h=info['Height']
        self.resolution=info['Resolution']
        self.center=info['Center']

        self.map_img=cv2.imread(os.path.join(map_dir,'wlc_map.png'))

        self._width = 192
        self._pixels_ev_to_bottom = 40
        self._pixels_per_meter = 5
        self._history_idx = [-16,-11,-6,-1]
        self._history_queue = deque(maxlen=20)

        self._image_channels = 3
        self._masks_channels = 3 + 3*len(self._history_idx)

        self.init_for_roach(info['shapes'])
    
    def init_for_roach(self, shapes):

        ratio = self.resolution/(1/self._pixels_per_meter)
        self.w = int(self.w*ratio)
        self.h = int(self.h*ratio)

        # self._world_offset=[0,0] 
        # self._world_offset= [-92.1625085, 325.87729350000001]
        self._world_offset= [308.1625085, 124.87729350000001]
        # self._world_offset[0]=self.center

        self.stop_lines=[]
        self.center_lines=[]
        self.bound_lines=[]
        self.drive_area=[]
        self.pix_routes=[]

        for s in shapes:
            points = np.array(s['points']) * ratio
            points = points.astype(np.int32)
            if 'stop' in s['label']:
                self.stop_lines.append(points)
            elif 'area' in s['label']:
                contour = points.reshape((-1, 1, 2))
                self.drive_area.append(contour)
            elif 'center' in s['label']:
                self.center_lines.append(points)
            elif 'route' in s['label']:
                points = resample_points_linear(points, step_size=4.95)
                self.pix_routes.append(points)
            else:
                self.bound_lines.append(points)
        
        # add another stop line
        self.stop_lines.append(
            np.array([[4373//2,1807//2],[4468//2,1808//2]],dtype=np.int32)
        )

        # road for drive area
        self._road= np.zeros((self.h,self.w), dtype=np.uint8)
        self._road=cv2.drawContours(self._road,self.drive_area, -1, 255, -1)
        
        # all lane marking    white_broken for lane changing
        self._lane_marking_all = np.zeros((self.h,self.w), dtype=np.uint8)
        self._lane_marking_white_broken = np.zeros((self.h,self.w), dtype=np.uint8)

        for l in self.center_lines:
            cpts = l[:-1]
            npts = l[1:]
            for p1,p2 in zip(cpts,npts):
                cv2.line(self._lane_marking_all,p1,p2,255,1)
                cv2.line(self._lane_marking_white_broken,p1,p2,255,1)
        
        for l in self.bound_lines:
            cpts = l[:-1]
            npts = l[1:]
            for p1,p2 in zip(cpts,npts):
                cv2.line(self._lane_marking_all,p1,p2,255,1)
        
        self.map_img = cv2.resize(self.map_img,(self.w,self.h),interpolation=cv2.INTER_LINEAR)

        cv2.imwrite(os.path.join(self.map_dir,'road.png'),self._road)
        cv2.imwrite(os.path.join(self.map_dir,'lane_marking_all.png'),self._lane_marking_all)
        cv2.imwrite(os.path.join(self.map_dir,'lane_marking_white_broken.png'),self._lane_marking_white_broken)            
 
    def _world_to_pixel(self, location, projective=False):
        """Converts the world coordinates to pixel coordinates"""
        # x = self._pixels_per_meter * (location[0] - self._world_offset[0])
        # y = self._pixels_per_meter * (self._world_offset[1] - location[1])

        x = (location[0] - self._world_offset[0]) * self._pixels_per_meter + self.w // 2
        y = self.h // 2 - (location[1] - self._world_offset[1]) * self._pixels_per_meter

        if projective:
            p = np.array([x, y, 1], dtype=np.float32)
        else:
            p = np.array([x, y], dtype=np.float32)
        return p
    
    def _get_warp_transform(self, ev_loc, ev_yaw):
        ev_loc_in_px = self._world_to_pixel(ev_loc)
        yaw = np.deg2rad(ev_yaw)

        forward_vec = np.array([np.cos(yaw), np.sin(yaw)])
        right_vec = np.array([np.cos(yaw + 0.5*np.pi), np.sin(yaw + 0.5*np.pi)])

        bottom_left = ev_loc_in_px - self._pixels_ev_to_bottom * forward_vec - (0.5*self._width) * right_vec
        top_left = ev_loc_in_px + (self._width-self._pixels_ev_to_bottom) * forward_vec - (0.5*self._width) * right_vec
        top_right = ev_loc_in_px + (self._width-self._pixels_ev_to_bottom) * forward_vec + (0.5*self._width) * right_vec

        src_pts = np.stack((bottom_left, top_left, top_right), axis=0).astype(np.float32)
        dst_pts = np.array([[0, self._width-1],
                            [0, 0],
                            [self._width-1, 0]], dtype=np.float32)
        return cv2.getAffineTransform(src_pts, dst_pts)

    def get_pix_route(self, loc, route_id, limit_flag=True):
        routes = self.pix_routes[route_id]

        nearest_id, nearest_dis = find_nearest(loc, routes)

        cur_route = routes[nearest_id:].copy()
        # cur_route = np.insert(cur_route, 0, loc)
        cur_route = np.concatenate(([loc], cur_route))
        if len(cur_route)>80 and limit_flag:
            cur_route=cur_route[:80]

        cur_route=cur_route.reshape((-1, 1, 2))

        return cur_route, nearest_dis
    
    def _get_history_masks(self, M_warp):
        qsize = len(self._history_queue)
        
        vehicle_masks, walker_masks, tl_green_masks, tl_yellow_masks, tl_red_masks, stop_masks = [], [], [], [], [], []
    
        for idx in self._history_idx:
            idx = max(idx, -1 * qsize)

            vehicles, walkers, tl_greens, tl_yellows, tl_reds, stops = self._history_queue[idx]

            # get tl_greens mask
            tl_green_mask = np.zeros((self._width,self._width), dtype=np.uint8)
            for tl_green in tl_greens:
                tl_green=tl_green.reshape(-1,1,2)
                p1,p2 = cv2.transform(tl_green, M_warp).astype(np.int32)
                cv2.line(tl_green_mask, p1[0],p2[0],color=1, thickness=6)
            tl_green_masks.append(tl_green_mask.astype(np.bool_))

            # get tl_yellows mask
            tl_yellow_mask = np.zeros((self._width,self._width), dtype=np.uint8)
            for tl_yellow in tl_yellows:
                tl_yellow=tl_yellow.reshape(-1,1,2)
                p1,p2 = cv2.transform(tl_yellow, M_warp).astype(np.int32)
                cv2.line(tl_yellow_mask, p1[0],p2[0],color=1, thickness=6)
            tl_yellow_masks.append(tl_yellow_mask.astype(np.bool_))

            # get tl_yellows mask
            tl_red_mask = np.zeros((self._width,self._width), dtype=np.uint8)
            for tl_red in tl_reds:
                tl_red=tl_red.reshape(-1,1,2)
                p1,p2 = cv2.transform(tl_red, M_warp).astype(np.int32)
                cv2.line(tl_red_mask, p1[0],p2[0],color=1, thickness=6)
            tl_red_masks.append(tl_red_mask.astype(np.bool_))

            # get stops mask
            stop_mask = np.zeros((self._width,self._width), dtype=np.uint8)
            for stop in stops:
                stop=stop.reshape(-1,1,2)
                p1,p2 = cv2.transform(stop, M_warp).astype(np.int32)
                cv2.line(stop_mask, p1[0],p2[0],color=1, thickness=6)
            stop_masks.append(stop_mask.astype(np.bool_))

            # get walk mask 
            walker_mask = np.zeros([self._width, self._width], dtype=np.uint8)
            for walker in walkers:
                walker = np.array(walker).reshape(-1,1,2)
                walker = cv2.transform(walker, M_warp).astype(np.int32)
                cv2.fillConvexPoly(walker_mask, np.round(walker).astype(np.int32), 1)
            walker_masks.append(walker_mask.astype(np.bool_))

             # get walk mask 
            vehicle_mask = np.zeros([self._width, self._width], dtype=np.uint8)
            for vehicle in vehicles:
                vehicle = np.array(vehicle).reshape(-1,1,2)
                vehicle = cv2.transform(vehicle, M_warp).astype(np.int32)
                cv2.fillConvexPoly(vehicle_mask, np.round(vehicle).astype(np.int32), 1)
            vehicle_masks.append(vehicle_mask.astype(np.bool_))

        return vehicle_masks, walker_masks, tl_green_masks, tl_yellow_masks, tl_red_masks, stop_masks
    
    def get_observation(self,loc, yaw, route_id=0, light_sign='g', objects=[]):
        
        M_warp = self._get_warp_transform(loc, yaw)
        # get road and lane
        road_mask = cv2.warpAffine(self._road, M_warp, (self._width, self._width)).astype(np.bool_)
        lane_mask_all = cv2.warpAffine(self._lane_marking_all, M_warp, (self._width, self._width)).astype(np.bool_)
        lane_mask_broken = cv2.warpAffine(self._lane_marking_white_broken, M_warp,(self._width, self._width)).astype(np.bool_)

        # get route mask
        loc_in_px = self._world_to_pixel(loc)
        route_in_pixel, _ = self.get_pix_route(loc_in_px,route_id)
        route_mask = np.zeros([self._width, self._width], dtype=np.uint8)

        route_warped = cv2.transform(route_in_pixel, M_warp)
        route_mask=cv2.polylines(route_mask, [np.round(route_warped).astype(np.int32)], False, 1, thickness=16)
        route_mask = route_mask.astype(np.bool_)#astype(np.uint8)

        # get light info 
        temp_points = [pts[0] for pts in self.stop_lines]
        nearest_stop_id, _ = find_nearest(loc_in_px, temp_points)
        sign_point = self.stop_lines[nearest_stop_id]
        # light_map = np.zeros((self.h,self.w), dtype=np.uint8)
        # p1,p2 = self.stop_lines[nearest_stop_id]
        # cv2.line(light_map,p1,p2,255,1)
        # light_mask = cv2.warpAffine(light_map, M_warp, (self._width, self._width)).astype(np.bool_)
        # light_masks=[light_mask,light_mask,light_mask,light_mask]
        tl_green,tl_yellow,tl_red,stops=[],[],[],[]
        if light_sign=='g':
            tl_green.append(sign_point)
        elif light_sign=='y':
            tl_yellow.append(sign_point)
        elif light_sign=='r':
            tl_red.append(sign_point)
        else:
            stops.append(sign_point)

        walkers=[]
        vehicles=[]
        for obj in objects:
            if obj[3]==0:
                pxp = self._world_to_pixel(obj[:2])
                corners = get_rotated_rect_corners(pxp[0], pxp[1], 8, 8, obj[2])
                walkers.append(corners)
                # l,t,r,b = pxp[0]-4,pxp[1]-4,pxp[0]+4,pxp[1]+4
                # walkers.append([[l,t],[r,t],[r,b],[l,b]])
            elif obj[3]==1:
                pxp = self._world_to_pixel(obj[:2])
                corners = get_rotated_rect_corners(pxp[0], pxp[1], 18, 9, obj[2])
                vehicles.append(corners)


        if len(self._history_queue) < 20:
            for i in range(20-len(self._history_queue)):
                self._history_queue.append((vehicles, walkers, tl_green,tl_yellow,tl_red,stops))
        else:
            self._history_queue.append((vehicles, walkers, tl_green,tl_yellow,tl_red,stops))

        vehicle_masks, walker_masks, tl_green_masks, tl_yellow_masks, tl_red_masks, stop_masks =self._get_history_masks(M_warp)


        # render
        image = np.zeros([self._width, self._width, 3], dtype=np.uint8)
        image[road_mask] = COLOR_ALUMINIUM_5
        image[route_mask] = COLOR_ALUMINIUM_3
        image[lane_mask_all] = COLOR_MAGENTA
        image[lane_mask_broken] = COLOR_MAGENTA_2

        h_len = len(self._history_idx)-1
        for i, mask in enumerate(stop_masks):
            image[mask] = tint(COLOR_YELLOW_2, (h_len-i)*0.2)
        for i, mask in enumerate(tl_green_masks):
            image[mask] = tint(COLOR_GREEN, (h_len-i)*0.2)
        for i, mask in enumerate(tl_yellow_masks):
            image[mask] = tint(COLOR_YELLOW, (h_len-i)*0.2)
        for i, mask in enumerate(tl_red_masks):
            image[mask] = tint(COLOR_RED, (h_len-i)*0.2)

        for i, mask in enumerate(walker_masks):
            image[mask] = tint(COLOR_CYAN, (h_len-i)*0.2)
        for i, mask in enumerate(vehicle_masks):
            image[mask] = tint(COLOR_BLUE, (h_len-i)*0.2)
        
        # masks
        c_road = road_mask * 255
        c_route = route_mask * 255
        c_lane = lane_mask_all * 255
        c_lane[lane_mask_broken] = 120

        c_tl_history = []
        for i in range(len(self._history_idx)):
            c_tl = np.zeros([self._width, self._width], dtype=np.uint8)
            c_tl[tl_green_masks[i]] = 80
            c_tl[tl_yellow_masks[i]] = 170
            c_tl[tl_red_masks[i]] = 255
            c_tl[stop_masks[i]] = 255
            c_tl_history.append(c_tl)

        c_vehicle_history = [m*255 for m in vehicle_masks]
        c_walker_history = [m*255 for m in walker_masks]

        # cv2.imwrite(os.path.join(self.map_dir,'t_render.png'),image)

        # render self ev 
        ev_mask = np.zeros([self._width, self._width], dtype=np.uint8)
        ev_corners = get_rotated_rect_corners(loc_in_px[0], loc_in_px[1], 18, 9, -yaw) # as yam is form lefttop of the image
        ev_vehicle = np.array(ev_corners).reshape(-1,1,2)
        ev_vehicle = cv2.transform(ev_vehicle, M_warp).astype(np.int32)
        cv2.fillConvexPoly(ev_mask, np.round(ev_vehicle).astype(np.int32), 1)
        ev_mask=ev_mask.astype(np.bool_)
        image[ev_mask] = tint(COLOR_RED, 0)
        # print(f'yaw:{yaw}')

        masks = np.stack((c_road, c_route, c_lane, *c_vehicle_history, *c_walker_history, *c_tl_history), axis=2)
        masks = np.transpose(masks, [2, 0, 1])

        obs_dict = {'rendered': image, 'masks': masks}

        # self._parent_actor.collision_px = np.any(ev_mask_col & walker_masks[-1])

        return obs_dict

    
    def is_ev_near_route(self, ev_loc, yaw , route_id, display=True):
        
        routes = self.pix_routes[route_id]

        ev_loc_in_px = self._world_to_pixel(ev_loc)
        _ , nearest_dis=self.get_pix_route(ev_loc_in_px,route_id)
        # print(nearest_dis)
        near_flag = nearest_dis<25

        if display:
            
            cpts = routes[:-1]
            npts = routes[1:]
            route_im=self.map_img.copy()
            for p1,p2 in zip(cpts,npts):
                # cv2.line(route_im, p1,p2,(255,0,0),3)
                cv2.line(route_im, tuple(p1.astype(np.int32)), tuple(p2.astype(np.int32)),color=(231,148,147), thickness=2)

            # cv2.circle(route_im,tuple(ev_loc_in_px.astype(np.int32)),5,(125,255,23),6)

            ev_box=get_rotated_rect_corners(ev_loc_in_px[0], ev_loc_in_px[1], 15, 8, yaw)
            # vehicle = np.array(ev_box).reshape(-1,1,2)
            # vehicle = cv2.transform(vehicle, M_warp).astype(np.int32)
            cv2.fillConvexPoly(route_im, np.round(ev_box).astype(np.int32), (124,81,20))

            route_im=cv2.resize(route_im,(1280,720),interpolation=cv2.INTER_LINEAR)
            cv2.imshow('evInMap',route_im)
            cv2.imwrite(os.path.join('/home/why/ws_zhang/carla-roach/wl_code/render_out',f'route_{route_id}.png'), route_im)

        return near_flag
    
    def is_reach_end_of_route(self, ev_loc, route_id):
        
        ev_loc_in_px = self._world_to_pixel(ev_loc)
        route , _=self.get_pix_route(ev_loc_in_px,route_id)
        
        return len(route)<5
    
    def overtake_route(self,loc,route_id, d = 2, l = 4):
        dpx = int(self._pixels_per_meter*d)
        lpx = int(l/0.5)
        px_thresh = int(lpx*0.7)
        ev_loc_in_px = self._world_to_pixel(loc)

        routes = self.pix_routes[route_id]
        eroutes = routes.copy()
        nearest_id, nearest_dis = find_nearest(ev_loc_in_px, routes)

        start_id=max(nearest_id-lpx,0)
        end_id = min(nearest_id+lpx,len(routes)-1)

        for  idx in range(start_id+1, end_id):
            diff =  abs(nearest_id-idx)
            if diff<px_thresh:
                r = 1-diff/lpx*0.1
            else:
                r = 1-diff/lpx

            ppt=routes[idx-1]
            mpt=routes[idx]
            npt=routes[idx+1]

            v_prev = mpt - ppt
            norm_prev = np.array([-v_prev[1], v_prev[0]])
            norm_prev = norm_prev / np.linalg.norm(norm_prev)
            
            v_next = npt - mpt
            norm_next = np.array([-v_next[1], v_next[0]])
            norm_next = norm_next / np.linalg.norm(norm_next)
            
            avg_norm = (norm_prev + norm_next) / 2
            avg_norm = avg_norm / np.linalg.norm(avg_norm)
            
            if np.linalg.norm(avg_norm) < 1e-5:
                avg_norm = norm_next
            
            eroutes[idx] = mpt - dpx * avg_norm *r
        
        self.pix_routes[route_id] = eroutes


if __name__ == '__main__':
    bev = BirdviewFmap()
    T=20
    for i in range(T):

        # 2225,1035
        # 2222,1000

        x=2225+(2222-2225)/(T-1)*(i)
        y=1035+(990-1035)/(T-1)*(i)

        if i<10:
            light_sign='r'
        elif i<16 and i>=10:
            light_sign='y'
        else:
            light_sign='g'
        # light_sign='g'

        loc=[347.29644775390625, 160.8419952392578]
        yaw = 82.0629590576979

        obs_dict=bev.get_observation(loc,yaw,
                            route_id=0, light_sign=light_sign, 
                            objects=[[351.29644775390625, 150.8419952392578+i*0.3, -89, 0],
                                    [348.29644775390625, 140.8419952392578, 90, 1]
                                    ])
        
        for n,mask in enumerate(obs_dict['masks']):
            cv2.imwrite(os.path.join('/home/why/ws_zhang/carla-roach/wl_code/render_out',f'a_mask{n}.png'),mask)
        
        obs_dict['rendered'] = cv2.cvtColor(obs_dict['rendered'],cv2.COLOR_BGR2RGB)
        cv2.imwrite(os.path.join('/home/why/ws_zhang/carla-roach/wl_code/render_out',f'arender.png'),obs_dict['rendered'])
        
    # bev.get_observation([2203/5,1021/5],90,
    #                     route_id=0, light_sign='g', 
    #                     objects=[[2210/5,1053/5, 30, 0],
    #                             [2225/5,1035/5, 90, 1]
    #                             ])

    # bev.get_observation([2391/5,1158/5],0)

    # pts = np.array([[2053.7727, 1982.0706],[2048.8298, 1981.9434],[2043.888 , 1981.7848],[2038.9473, 1981.5947]])
    # pts =np.array([[2189.        ,  711.        ],
    #    [2189.35687481,  715.99624731],
    #    [2189.71374962,  720.99249463],
    #    [2190.07062442,  725.98874194],
    #    [2190.42749923,  730.98498926],
    #    [2190.78437404,  735.98123657],
    #    [2191.1646395 ,  740.97567396],])
    # pts1= pts[:-1]
    # pts2= pts[1: ]
    # print(pts1,pts2)
    # for p1,p2 in zip(pts1,pts2):
    #     pix = np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)
    #     print(pix)

 