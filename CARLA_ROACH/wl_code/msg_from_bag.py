import bagpy
from bagpy import bagreader
import rosbag
from datetime import datetime

bagFile=r'/home/why/ws_zhang/carla-roach/wl_code/westLake_University0716_1/ctrl0507.bag'

b = bagreader(bagFile)
#查看所有的topics
# print(b.topic_table)
'''
0                         /current_pose         geometry_msgs/PoseStamped           1123   9.994862
1                     /current_velocity        geometry_msgs/TwistStamped           1124   9.994862
2  /vehicle/VCU_status/vehicle_feedback        geometry_msgs/TwistStamped           5616  49.977408
3    /vehicle/VCU_status/vehicle_status  diagnostic_msgs/DiagnosticStatus           5616  49.980386
'''

bag = rosbag.Bag(bagFile, "r")

# evt_data = bag.read_messages("/dvs/events")
# # raw_data = bag.read_messages("/usb_cam/image_raw")
# # raw_data = bag.read_messages("/dvs_rendering/compressed")
# raw_data = bag.read_messages("/usb_cam/image_raw/compressed")

def get_date_from_secs(secs , nsecs):
    # 合并为总秒数（含纳秒小数）
    total_seconds = secs + nsecs * 1e-9

    # 转换为UTC时间
    utc_time = datetime.utcfromtimestamp(total_seconds)
    return utc_time
    print("UTC时间:", utc_time.strftime("%Y-%m-%d %H:%M:%S.%f"))

def get_pose_msgs(cnt=0):
    pose_data = bag.read_messages("/current_pose")
    pre_time=0
    count=0
    pose=None
    for topic, msg , t in pose_data:
        # print(topic, msg , t )

        if count==cnt:
            pose = msg.pose
        count+=1

    # print(f'count:{count}')
    return pose


def get_curvel_msgs(cnt=0):
    curvel_data = bag.read_messages("/current_velocity")
    pre_time=0
    count=0
    twist=None
    for topic, msg , t in curvel_data:

        # print(topic, msg , t )

        if count==cnt:
            twist = msg.twist
        count+=1
        # if abs(msg.twist.angular.x)>0.1 or abs(msg.twist.angular.y)>0.1 or abs(msg.twist.angular.z)>0.1:
        #     # print(topic, msg , t )
        #     # print(f'{count}: {msg.twist}')
        #     # print(f'{count}: {msg.twist.linear.x},{msg.twist.angular.z}')
        #     #         stamp: 
        #     # secs: 1746605542
        #     # nsecs: 622122000

        #     utc_time=get_date_from_secs(msg.header.stamp.secs,msg.header.stamp.nsecs)
        #     # print(utc_time.strftime("%Y-%m-%d %H:%M:%S.%f"))
        #     # print(utc_time.strftime("%M-%S.%f"))
        #     print('{}: {:.2f}, {:.2f},  time:{}'.format(count,msg.twist.linear.x,msg.twist.angular.z,utc_time.strftime("%M-%S.%f")))
        
        # utc_time=get_date_from_secs(msg.header.stamp.secs,msg.header.stamp.nsecs)
            
        # print('{}: {:.2f}, {:.2f},  time:{}'.format(count,msg.twist.linear.x,msg.twist.angular.z,utc_time.strftime("%M-%S.%f")))
        
        # if count>30:
        #     break

    return twist

def get_vel_feedback_msgs(cnt=0):
    velfb_data = bag.read_messages("/vehicle/VCU_status/vehicle_feedback")
    pre_time=0
    count=0
    twist=None
    for topic, msg , t in velfb_data:

        # print(topic, msg , t )
        

        if int(count/5)==cnt:
            twist = msg.twist
        count+=1
        # if  abs(msg.twist.angular.y)>0.01 or abs(msg.twist.angular.z)>0.01: #abs(msg.twist.angular.x)>0.1 or
        if (count-1)%5 !=0:
            continue

        # if abs(msg.twist.angular.x) >7:
        #     # print(topic, msg , t )
        #     print(f'{count}: {msg.twist.linear},{msg.twist.angular}')
        #     # utc_time=get_date_from_secs(msg.header.stamp.secs,msg.header.stamp.nsecs)
        #     # print('{}: {:.2f}, {:.2f},  time:{}'.format(count/5,msg.twist.linear.x,msg.twist.angular.x, utc_time.strftime("%M-%S.%f")))
        

        # # utc_time=get_date_from_secs(msg.header.stamp.secs,msg.header.stamp.nsecs)
        # # print('{}: {:.2f}, {:.2f},  time:{}'.format(count/5,msg.twist.linear.x,msg.twist.angular.x, utc_time.strftime("%M-%S.%f")))
        
        # if count>5000:
        #     break

    return twist

if __name__ == '__main__':
    # x = get_vel_msgs(cnt=500)
    x = get_vel_feedback_msgs(cnt=500)