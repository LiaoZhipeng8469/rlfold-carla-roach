import cv2
import numpy as np

cls_carlav15=['None','Roads','Sidewalks','Buildings','Walls', 'Fences', 'Poles', 'TrafficLight','TrafficSigns', 'Vegetation',
          'Terrain', 'Sky', 'Pedestrians', 'Rider', 'Car', 'Truck', 'Bus', 'Train', 'Motorcycle', 'Bicycle', 'Static',
          'Dynamic', 'Other', 'Water', 'RoadLines', 'Ground', 'Bridge', 'RailTrack','GuardRail',]

cls_carlav12=['None', 'Buildings', 'Fences', 'Other', 'Pedestrians', 'Poles', 'RoadLines', 'Roads', 'Sidewalks',
          'TrafficSigns', 'Vegetation', 'Vehicles', 'Walls', 'Sky', 'Ground', 'Bridge', 'RailTrack', 'GuardRail',
          'TrafficLight', 'Static', 'Dynamic', 'Water', 'Terrain',]

output_mapping=[]
for id, n in enumerate(cls_carlav15):
    if n in cls_carlav12:
        output_mapping.append(cls_carlav12.index(n))
    elif n in ['Rider']:
        output_mapping.append(4)
    elif n in ['Car','Truck','Bus','Train','Motorcycle','Bicycle']:
        output_mapping.append(10)
    else:
        output_mapping.append(0)
        print(n)
# print(dict,len(dict.keys()))
output_mapping=np.array(output_mapping)

def remap_seg2oldversion(seg):
    new_mapped_seg = output_mapping[seg]
    return new_mapped_seg.astype(np.uint8)