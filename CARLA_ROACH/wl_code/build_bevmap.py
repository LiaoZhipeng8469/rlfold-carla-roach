import sys
sys.path.append('/home/why/ws_zhang/carla-roach')

import os
import numpy as np
import open3d as o3d
import pandas as pd
import cv2
import matplotlib.pyplot as plt


def read_hdmap_csv(file_path):
    """读取高精地图CSV文件，处理特殊格式（如BoundaryData的坐标串）"""
    df = pd.read_csv(file_path)
    # 处理坐标字符串（如area.csv的BoundaryData）
    if 'BoundaryData' in df.columns:
        df['BoundaryCoords'] = df['BoundaryData'].apply(
            lambda s: [list(map(float, p.split(','))) for p in s.split(';')]
        )
    return df

def world_to_pixel(xy, center=(0, 0),resolution=0.1,width=500,height=500):
    pixel_x = ((xy[:, 0] - center[0]) / resolution + width // 2).astype(int)
    pixel_y = (height // 2 - (xy[:, 1] - center[1]) / resolution).astype(int)
    return np.column_stack((pixel_x, pixel_y))

if __name__ == '__main__':

    # print(np.sqrt(77.36842105263167**2+3.6842105263158373**2)*0.1)
    
    
    if True:
        hdmap_dir='/home/why/ws_zhang/carla-roach/wl_code/westLake_University0716_1'

        # 1. read PCD
        pcd = o3d.io.read_point_cloud(f"{hdmap_dir}/campusA1toPG.pcd")
        points = np.asarray(pcd.points)
        xy_points = points[:, :2]

        print(xy_points[0])

        minx=np.min(xy_points[:,0])
        miny=np.min(xy_points[:,1])
        maxx=np.max(xy_points[:,0])
        maxy=np.max(xy_points[:,1])

        # print(minx,miny,maxx,maxy)
        bound=[minx,miny,maxx,maxy]
        
        center=[(maxx-minx)/2.0 + minx,(maxy-miny)/2.0+miny]

        print(f'bound:{bound}, center:{center}') # bound:[-77.102043, -79.714043, 693.42706, 329.46863], center:[308.1625085, 124.87729350000001]

        width, height, resolution = 8000, 4096, 0.1
        # bev_image = np.zeros((height, width, 3), dtype=np.uint8)
        bev_image = np.ones((height, width, 3), dtype=np.uint8)*255
        

        pixel_pcd = world_to_pixel(xy_points,center,resolution,width, height)
        for x, y in pixel_pcd:
            if 0 <= x < width and 0 <= y < height:
                bev_image[y, x] = [0, 0, 255]

        # for i in range(len(lane_points) - 1):
        #     p1 = tuple(world_to_pixel(lane_points[i:i+1])[0])
        #     p2 = tuple(world_to_pixel(lane_points[i+1:i+2])[0])
        #     cv2.line(bev_image, p1, p2, (0, 255, 0), 2)

        cv2.circle(bev_image, (width // 2, height // 2), 5, (255, 0, 0), -1)

        cv2.imwrite('/home/why/ws_zhang/carla-roach/wl_code/wlc_map.png',bev_image)


        # # 读取area.csv
        # area_df = pd.read_csv(os.path.join(hdmap_dir,"area.csv"))  # 列：AID, SLID, ELID

        # # 读取lane.csv（假设包含车道起点/终点坐标）
        # lane_df = pd.read_csv(os.path.join(hdmap_dir,"lane.csv"))  # 列：LaneID, StartX, StartY, EndX, EndY

        # dtlane_df = pd.read_csv(os.path.join(hdmap_dir,"dtlane.csv"))

        # print(f'area_df:{area_df},\n lane_df:{lane_df}, \n dtlane_df:{dtlane_df}')


        # x, y = [0.0], [0.0]  # 假设起点为(0,0)
        # for i in range(1, len(dtlane_df)):
        #     dx = dtlane_df.loc[i, 'Dist'] - dtlane_df.loc[i-1, 'Dist']
        #     angle = dtlane_df.loc[i-1, 'Dir']
        #     x.append(x[-1] + dx * np.cos(angle))
        #     y.append(y[-1] + dx * np.sin(angle))

        
        # for _x,_y in zip(x,y):
        #     _x = ((_x - center[0]) / resolution + width // 2).astype(int)
        #     _y = (height // 2 - (_y - center[1]) / resolution).astype(int)

        #     if 0 <= _x < width and 0 <= _y < height:
        #         # bev_image[_y, _x] = [255, 0, 0]
        #         cv2.circle(bev_image, (_x, _y), 5, (255, 0, 0), -1)

        # cv2.imwrite('/home/why/ws_zhang/carla-roach/wl_code/wlc_map.png',bev_image)
        # print(x,y)

        # 保存结果
        # plt.imshow(cv2.cvtColor(bev_image, cv2.COLOR_BGR2RGB))
        # plt.axis('off')
        # plt.savefig("bev.png", bbox_inches='tight', dpi=300)
        # plt.show()

            # [
            #   4372.105263157894,
            #   1792.6315789473683
            # ],
            # [
            #   4449.473684210526,
            #   1788.9473684210525
            # ]
    
    

    