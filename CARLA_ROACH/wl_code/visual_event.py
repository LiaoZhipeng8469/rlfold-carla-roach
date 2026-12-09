import cv2
import numpy as np
import os 
from tqdm import tqdm


dir = '/media/why/4Tdisk/WU-ADD'

# for i in  range(202,491):
# for i in  range(202,203):
for i in  [323]:
    img_dir = os.path.join(dir, 'rgb_images/{:04d}'.format(i))

    img_lst = os.listdir(img_dir)
    img_lst.sort()

    video_name = '/home/why/ws_zhang/carla-roach/outputs/video/{:04d}.mp4'.format(i)
    frame = cv2.imread(os.path.join(img_dir, img_lst[0]))
    height, width, layers = frame.shape
    fps = 30
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # MP4格式编码器
    video = cv2.VideoWriter(video_name, fourcc, fps, (width, height))
    
    for n in tqdm(img_lst):
        img_pth = os.path.join(img_dir,n)
        img=cv2.imread(img_pth)

        # cv2.imshow('img',img)
        # cv2.waitKey(10)

        video.write(img)
    
    video.release()
    print(f"视频已生成: {video_name}")