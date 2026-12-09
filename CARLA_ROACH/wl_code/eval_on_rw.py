import sys
sys.path.append('/home/why/ws_zhang/carla-roach')

import os
import cv2
import numpy as np
import math

import torch
from wl_code.birdview_from_map import BirdviewFmap,vec_global_to_ref,euler_from_quaternion
from wl_code.roach_agent_for_rw import RlBirdviewAgent4RW
from wl_code.spikyolo import SpikYOLOV3,YOLOV3_qcfs,resizepad,pre_process,draw_on_frame
from wl_code.utils.tracker import SpatialPosTck

try:
    ROS_EXIST=False
    # import rospy
    # # from autoware_msgs.msg import VehicleCmd
    # # from run.src.waypoints3 import WayConv1D
    # from geometry_msgs.msg import PoseStamped  # 导入PoseStamped消息类型
    # # from autoware_msgs.msg import Lane  # 导入Lane消息类型
    # from geometry_msgs.msg import TwistStamped  # 导入TwistStamped消息类型
    from nav_msgs.msg import Odometry             # 导入gps消息类型
    from std_msgs.msg import Float32MultiArray
    from sensor_msgs.msg import Image as ImageMsg
    from wl_code.utils.cv_bridge_py3 import  CvBridge,CvBridgeError
except:
    ROS_EXIST=False
    print("ROS does not EXIST")

def calculate_yaw_degree(point1, point2):
    x1, y1 = point1
    x2, y2 = point2
    
    # 计算两点之间的差值
    delta_x = x2 - x1
    delta_y = y2 - y1

    radians = math.atan2(delta_y, delta_x)
    
    degrees = math.degrees(radians)
    
    yaw_degree = (90 - degrees) % 360
    
    return yaw_degree
    
class RosWrapper():

    def __init__(self,
                 bev_map_dir='/home/why/ws_zhang/carla-roach/wl_code/wlc_map',
                 agent_conf='/home/why/ws_zhang/carla-roach/pretrained/Roach/config_agent_4rw.yaml',
                 agent_ckpt= '/home/why/ws_zhang/carla-roach/pretrained/Roach/ckpt_11833344.pth',
                 detect_cfg= '/home/why/ws_zhang/carla-roach/wl_code/model/yolo_cfg.py',
                 detect_ckpt= '/home/why/ws_zhang/carla-roach/wl_code/weights/spikyolo.pth',
                 ):
        self.bev_map = BirdviewFmap(map_dir=bev_map_dir)

        # self.rlagent = RlBirdviewAgent4RW(path_to_conf_file=agent_conf,ckpt=agent_ckpt)
        self.rlagent = RlBirdviewAgent4RW(path_to_conf_file='/home/why/ws_zhang/carla-roach/outputs/2025-06-14/15-48-25/config_agent.yaml',
                                          ckpt='/home/why/ws_zhang/carla-roach/outputs/2025-06-14/15-48-25/ckpt/ckpt_110592.pth')

        self.init_flag=False

        self.dt = 0.1

        self.ev_control = None

        if ROS_EXIST:
            self.current_pose =None
            rospy.init_node("ctrl_pub_node",anonymous=True)
            # self.pub_cmd = rospy.Publisher('/vehicle_cmd0', VehicleCmd, queue_size=10)

            # self.sub1_ = rospy.Subscriber("final_waypoints", Lane, self.callbackFromWayPoints, queue_size=10)
            self.sub_pose = rospy.Subscriber("current_pose", PoseStamped, self.callbackFromCurrentPose, queue_size=10)
            self.sub_vcus = rospy.Subscriber("vehicle/VCU_status/vehicle_feedback", TwistStamped, self.callbackFromVehicleFeedback, queue_size=10)
            self.sub_curv = rospy.Subscriber("current_velocity", TwistStamped, self.callbackFromVehicleFeedback, queue_size=10)

            # self.sub_odom = rospy.Subscriber("gps/ins", Odometry, self.callbackFromGnss, queue_size=10)

            self.sub_image = rospy.Subscriber("image_raw", ImageMsg,  self.imageCallback, queue_size=1, buff_size=2**24)
            self.pub_render_img = rospy.Publisher("/spikeyolo_image", ImageMsg, queue_size=1)

            self.pub_ctl = rospy.Publisher('/control_array_topic', Float32MultiArray, queue_size=10)

            self.cv_bridge = CvBridge()

            self.init_flag=True
        
        # init detect model 
        self.detector = None
        self.tracker = None
        if os.path.exists(detect_cfg) and os.path.exists(detect_ckpt):
            self.init_detector(detect_cfg,detect_ckpt)
        
        self.cv_image = None
        self.image_flag = False
        self.image_shape=None
    
    def init_detector(self,cfg_path, ckpt_path):
        if 'qcfs' in cfg_path:
            self.detector = YOLOV3_qcfs(cfg_path)
        else:
            self.detector = SpikYOLOV3(cfg_path)

        if torch.cuda.is_available():
            self.detector.cuda()
            ckpt_info = torch.load(ckpt_path)
            self.device = torch.device('cuda')
        else:
            ckpt_info = torch.load(ckpt_path,map_location='cpu')
            self.device = torch.device('cpu')
        
        pretrained_net = ckpt_info['model']
        net_state = self.detector.state_dict()
        state = {}
        for k, v in pretrained_net.items():
            if k not in net_state.keys() or v.size() != net_state[k].size():
                print('skip weights: ' + k)
                continue
            state[k] = v
        self.detector.load_state_dict(state, strict=False)

        self.detector.eval()

        self.tracker=SpatialPosTck(self.detector.cfg.img_w, self.detector.cfg.img_h)

        print('---------- init SpikYOLOV3-tiny detector ----------')
        return  
    
    def imageCallback(self, msg):
        try:
            self.cv_image = self.cv_bridge.c3_imgmsg_to_cv2(msg, "bgr8")
            
            self.image_flag=True
            if self.image_shape is None:
                h,w,_=self.cv_image.shape
                self.image_shape=(w,h)

            #l.writer_lock.release()
            # lck.reader_lock.release()
        except CvBridgeError as e:
            print(e)
        return True

    def callbackFromCurrentPose(self, msg):
        # 存储当前车辆位置
        self.current_pose = msg.pose

        # print(self.current_pose)

        # # 找到距离当前车辆位置最近的下一个轨迹点
        # if self.global_waypoints:
        #     nearest_waypoint = self.find_nearest_waypoint_index(self.current_pose.position)
        #     # 这里可以添加逻辑来处理找到的最近轨迹点
        #     points_array = np.array([nearest_waypoint.position.x, nearest_waypoint.position.y, nearest_waypoint.position.z], dtype=np.float32)

        #     dx = nearest_waypoint.position.x - self.current_pose.position.x
        #     dy = nearest_waypoint.position.y - self.current_pose.position.y
        #     x = self.current_pose.orientation.x
        #     y = self.current_pose.orientation.y
        #     z = self.current_pose.orientation.z
        #     w = self.current_pose.orientation.w
        #     yaw = math.atan2(2*(w*z+x*y), 1-2*(y**2+z**2))
        #     yaw_degree = math.degrees(yaw)

        #     self.local_x = dx * math.cos(yaw) + dy * math.sin(yaw)
        #     self.local_y =  - dx * math.sin(yaw) + dy * math.cos(yaw)

        #     points_array = np.array([self.local_x,self.local_y,0], dtype=np.float32)
        #     self.waypoints = np.array([points_array,points_array], dtype=np.float32)

    def callbackFromVehicleFeedback(self, msg):
        # 存储当前车辆位置
        self.vehicle_feedback = msg.twist
        velocity = self.vehicle_feedback.linear
        # angle = self.vehicle_feedback.angular

        self.linear = np.array([velocity.x], dtype=np.float32)
        # self.steer = np.array([angle.x], dtype=np.float32)
    
    def callbackFromCurrentVelocity(self, msg):
        # 存储当前车辆位置
        self.current_vel = msg.twist
        # velocity = self.vehicle_feedback.linear
        angular = self.current_vel.angular

        # self.speed = np.array([velocity.x], dtype=np.float32)
        self.angular = np.array([angular.z], dtype=np.float32)

    def callbackFromGnss(self, msg):
        self.gps_ins = msg.pose.pose
        self.gnss = np.array([[self.gps_ins.position.x, self.gps_ins.position.y, self.gps_ins.position.z]], dtype=np.float32)
    
    def run_route(self, route_id):
        # if not self.init_flag:
        #     raise Exception( 'RosWrapper does not finish init ...')
        
        # is_ev_in_route = self.bev_map.is_ev_near_route( [2203/5,1021/5], 90, route_id, display=False)

        # if not is_ev_in_route:
        #     raise Exception( f'ego agent does not in current route:{route_id}, can not start to navigate!')
        
        finish_route=False

        self.route_id = route_id

        while not finish_route:
            # vehicle_cmd = VehicleCmd()
            array_data = Float32MultiArray()
            
            ev_loc, ev_yaw=self.get_ev_trans()

            # print(ev_loc, ev_yaw)

            finish_route = self.bev_map.is_reach_end_of_route(ev_loc, route_id)
            if finish_route:
                print('------------------------------------------------------\n----------------- finish route -----------------------')
                print('------------------------------------------------------\n----------------- stop autobot -----------------------')
                print('------------------------------------------------------')
                # vehicle_cmd.ctrl_cmd.linear_velocity = 0  # 将油门动作设置到消息中
                # vehicle_cmd.ctrl_cmd.steering_angle = 0 # 将转向动作设置到消息中
                # vehicle_cmd.brake_cmd.brake = 1
                # self.publisher.publish(vehicle_cmd)
                array_data.data = [0, 0, 1]
                # self.pub_ctl.publish(array_data) 
                break


            light_sign, detections = self.get_light_and_detections(ev_loc, ev_yaw)

            # get bev mask from pre-built map
            obs_bev = self.bev_map.get_observation(ev_loc, ev_yaw, route_id=route_id, light_sign=light_sign, objects=detections)
            obs_ctr = self.get_ev_control()
            obs_vel = self.get_ev_velocity()
           
            # get control command
            input_data = {'birdview':obs_bev,
                        'control': obs_ctr,
                        'velocity':obs_vel}
            
            throttle, steer, brake =self.rlagent.run_step(input_data)

            self.ev_control=[throttle, steer, brake]

            # print(' throttle:{}, steer:{}, brake:{}'.format( throttle, steer, brake))
            if True:
                draw_image = obs_bev['rendered'].copy() 
                draw_image = cv2.cvtColor(draw_image,cv2.COLOR_BGR2RGB)
                # render control messages
                texts = 'throttle:{:.2f},steer:{:.2f},brake:{:.2f}'.format( throttle, steer, brake)
                font = cv2.FONT_HERSHEY_SIMPLEX
                fontScale = 0.5
                thickness = 1
                for n, text in enumerate(texts.split(',')):
                    draw_image = cv2.putText(draw_image, text, (int(10), int(12)*(n+1)), font, fontScale, (255,255,255), thickness, cv2.LINE_AA)

                if self.count%20==0:
                    cv2.imwrite(os.path.join('/home/why/ws_zhang/carla-roach/wl_code/outputs/render_out',f'render_{self.count}_{light_sign}.png'), draw_image)        
                    print(f'-----------------------------------------------image save count:{self.count}')
            if self.count>500:
                break

            # publish control command to 
            
            # vehicle_cmd.ctrl_cmd.linear_velocity = throttle  # 将油门动作设置到消息中
            # vehicle_cmd.ctrl_cmd.steering_angle = steer # 将转向动作设置到消息中
            # vehicle_cmd.brake_cmd.brake = int(brake)
            # self.publisher.publish(vehicle_cmd) 
            

            array_data.data = [throttle, steer, brake]
            # self.pub_ctl.publish(array_data) 
            
        cv2.destroyAllWindows()
        return 

    def get_ev_trans(self):
        # print('get_ev_trans is not finished yet...')
        # return [2203/5,1021/5], 90
        # 322,194
        
        if not ROS_EXIST:
            # if not hasattr(self,'count'):
            #     self.count=0
                # self.cur_routes,_=self.bev_map.get_pix_route([2203,1021],0,limit_flag=False)
            
            # p1 = self.cur_routes[ self.count][0]
            # p2 = self.cur_routes[ self.count+1][0]
            # self.count+=1
            # return [p1[0]/5,p1[1]/5], calculate_yaw_degree(p1,p2)

            '''
            Using pose msg from record bag file
            '''
            from wl_code.msg_from_bag import get_pose_msgs
            if not hasattr(self,'count'):
                self.count=0
            else:
                self.count+=1
            self.current_pose=get_pose_msgs(self.count)
            if self.current_pose is None:
                raise Exception( f'No pose msg received...') 
                
        ev_x = self.current_pose.position.x
        ev_y = self.current_pose.position.y
        x = self.current_pose.orientation.x
        y = self.current_pose.orientation.y
        z = self.current_pose.orientation.z
        w = self.current_pose.orientation.w
                
        # quaternion = [x, y, z, w]
        # roll, pitch, yaw = euler_from_quaternion(quaternion)

        yaw = math.atan2(-2*(w*z+x*y), 1-2*(y**2+z**2))
        yaw_degree = math.degrees(yaw)

        # if self.count<300:
        #     yaw_degree=20

        return [ev_x,ev_y], yaw_degree       
        
    
    def get_light_and_detections(self,ev_loc, ev_yaw):
        ''' to get current traffic sign and detction objects 
        light in ['r','g','y']
        object: [x,y, yaw, class_id]  x,y,yaw in real world map coordinate, class_id 0:pedestrian 1:vehicle
        '''
        # print('get_light_and_detections is not finished yet...')

        if self.cv_image is None or self.detector is None:
             return 'g', []

        # ''' detect from image '''
        # frame = self.cv_image.copy()

        frame = cv2.imread('/home/why/ws_zhang/carla-roach/wl_code/samples/1747643724490502155.png')

        frame,input = self.detector.pre_image(frame,self.device)
        with torch.no_grad():
            output = self.detector(input)
        frame, detections =  self.detector.post_result( frame, output[0])

        if ROS_EXIST:
            detect_image_msg = self.cv_bridge.cv2_to_imgmsg(frame, "rgb8")
            self.pub_render_img.publish(detect_image_msg)

        cv2.imwrite(os.path.join('/home/why/ws_zhang/carla-roach/wl_code/outputs/detect.png'), frame)        

        # detections=[{'box':[368-367, 208-20 ,368-347, 208+20],'label':'person'}]
        
        self.tracker.update(detections, ev_loc, ev_yaw)
        tckobjs = self.tracker.get_tck_obj()
        
        light='g'
        objs=[]
        for tck in tckobjs:
            if tck.confirm_cnt>0:
            # if tck.confirm:
                # filter if we add crop center image on the right
                filter_crop=True if self.detector.cfg.crop_center4detect else False
                # filter_crop = False
                if 'light' in tck.label:
                    
                    pos_trh= self.detector.cfg.img_w-self.detector.cfg.crop_w if filter_crop else 0
                    if tck.box[0]<pos_trh:
                        continue

                    light = {'red_light':'r', 'yellow_light':'y', 'green_light':'g'}[tck.label]
                else:
                    pos_trh= self.detector.cfg.img_w-self.detector.cfg.crop_w if filter_crop else self.detector.cfg.img_w
                    if tck.box[2]>pos_trh:
                        continue

                    id = {'person':0,'vehicle':1}[tck.label]
                    obj = [tck.wd_pos[0], tck.wd_pos[1], tck.wd_yaw, id]
                    objs.append(obj)
                    if tck.over_take_flag:
                        tck.disable_overtake()
                    # if not hasattr(self, 'overtaked'):
                        self.bev_map.overtake_route(tck.wd_pos, self.route_id)
                        self.overtaked=True
                        

        return light, objs

    def get_ev_control(self,):
        # print('get_ev_control is not finished yet...')
        speed_limit=5
        if self.ev_control is None:
            throttle,steer,brake , gear =0,0,0,0
        else:
            throttle,steer,brake = self.ev_control
            gear =1 # 电动车没有挡位 默认1
       
        obs_ctr = {
            'throttle': np.array([throttle], dtype=np.float32),
            'steer': np.array([steer], dtype=np.float32),
            'brake': np.array([brake], dtype=np.float32),
            'gear': np.array([gear], dtype=np.float32),
            'speed_limit': np.array([speed_limit], dtype=np.float32),
        }
        return obs_ctr
    
    def get_ev_velocity(self,yaw=0):
        # print('get_ev_velocity is not finished yet...')
        # get velocity

        # vel_ev_x, vel_ev_y=1, 0
        # vel_in_ref = vec_global_to_ref([vel_ev_x,vel_ev_y,0],yaw)
        # obs_vel = {'vel_xy':np.array([vel_in_ref[0], vel_in_ref[1]], dtype=np.float32)}


        if not ROS_EXIST:
            from wl_code.msg_from_bag import get_curvel_msgs, get_vel_feedback_msgs
            if not hasattr(self,'count'):
                self.count=0

            self.current_vel = get_curvel_msgs(self.count)

            self.vehicle_feedback =  get_vel_feedback_msgs (self.count)

            velocity = self.vehicle_feedback.linear
            self.linear = np.array([velocity.x], dtype=np.float32)
            
            angular = self.current_vel.angular
            self.angular = np.array([angular.z], dtype=np.float32)

        theta = self.angular * self.dt

        v_x = self.linear * math.cos(theta)
        v_y = self.linear * math.sin(theta)

        obs_vel = {'vel_xy':np.array([v_x[0], v_y[0]], dtype=np.float32)}

        # print('vel_xy : {}'.format(obs_vel['vel_xy']))
        return obs_vel



def test():
    bev = BirdviewFmap(map_dir='/home/why/ws_zhang/carla-roach/wl_code/wlc_map')
    agent = RlBirdviewAgent4RW(path_to_conf_file='/home/why/ws_zhang/carla-roach/pretrained/Roach/config_agent_4rw.yaml')

    T=30
    for i in range(T):
        x=2225+(2222-2225)/(T-1)*(i)
        y=1035+(990-1035)/(T-1)*(i)

        # auto bot location 
        autobot_loc = [2203/5,900/5]
        autobot_loc = [2232/5,1097/5]
        # autobot_loc = [2178/5,1129/5]
        autobot_yaw = 90

        # navigation route
        route_id = 0

        # current traffic light
        light_sign = 'g'

        # detect object with [ x, y, yaw, class_id]
        objects = [[x/5,y/5, 90, 1],[2210/5,1053/5, 30, 0]]      #[2210/5,1053/5, 30, 0] 

        # get control
        throttle,steer,brake=1,0,0
        gear =1 # 电动车没有挡位 默认1
        speed_limit=5
        obs_ctr = {
            'throttle': np.array([throttle], dtype=np.float32),
            'steer': np.array([steer], dtype=np.float32),
            'brake': np.array([brake], dtype=np.float32),
            'gear': np.array([gear], dtype=np.float32),
            # 'speed_limit': np.array([speed_limit], dtype=np.float32),
        }

        # get velocity
        vel_ev_x, vel_ev_y=1, 0
        vel_in_ref = vec_global_to_ref([vel_ev_x,vel_ev_y,0],autobot_yaw)
        obs_vel = {'vel_xy':np.array([vel_ev_x, vel_ev_y], dtype=np.float32)}

        # get bev mask from pre-built map
        obs_bev = bev.get_observation(autobot_loc, autobot_yaw,                                      
                                      route_id=route_id,                                      
                                      light_sign=light_sign,                                      
                                      objects=objects)
        
        input_data = {'birdview':obs_bev,
                      'control': obs_ctr,
                      'velocity':obs_vel}
        
        control=agent.run_step(input_data)

        print(control)
        
        cv2.imwrite(os.path.join('/home/why/ws_zhang/carla-roach/wl_code/render_out',f'render_{i}.png'),obs_bev['rendered'])

def test_bag():
    import bagpy
    from bagpy import bagreader
    import rosbag
    bagFile=r'/home/why/ws_zhang/carla-roach/wl_code/westLake_University0716_1/ctrl0507.bag'

    b = bagreader(bagFile)
    #查看所有的topics
    print(b.topic_table)

    bag = rosbag.Bag(bagFile, "r")
    pose_data = bag.read_messages("/current_pose")
    # evt_data = bag.read_messages("/dvs/events")
    # # raw_data = bag.read_messages("/usb_cam/image_raw")
    # # raw_data = bag.read_messages("/dvs_rendering/compressed")
    # raw_data = bag.read_messages("/usb_cam/image_raw/compressed")

    pre_time=0
    count=0


    for topic, msg , t in pose_data:
        # for etopic, emsg , et in evt_data:
        #     print(etopic)

        print(topic, msg , t )

        # cur_time=msg.header.stamp.to_time()
        # print("count:{}, cur time: {}, dt:{}".format(count,cur_time,cur_time-pre_time))

        # pre_time=cur_time
        # count+=1
        # # cv_img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
        # img = bridge.compressed_imgmsg_to_cv2(msg, desired_encoding='passthrough')

        # # img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        # cv2.imshow('frame', img)
        # cv2.imwrite('./Turn1021/frame_{:05d}.jpg'.format(count),img)
        # if cv2.waitKey(5) & 0xFF == ord('q'):
        #     break

if __name__ == '__main__':
    # detect_cfg= '/home/why/ws_zhang/carla-roach/wl_code/model/yolo_cfg.py'
    # detect_ckpt= '/home/why/ws_zhang/carla-roach/wl_code/weights/spikyolo.pth'

    detect_cfg = '/home/why/ws_zhang/carla-roach/wl_code/model/yolo_cfg_qcfs.py'
    detect_ckpt='/home/why/ws_zhang/carla-roach/wl_code/weights/yolo_qcfs0.pth'

    roswpr=RosWrapper(
        detect_cfg= detect_cfg,
        detect_ckpt= detect_ckpt,
        )

    roswpr.run_route(0) 

    # obs_bev = roswpr.bev_map.get_observation([], ev_yaw, route_id=route_id, light_sign=light_sign, objects=detections)

    # test_bag()