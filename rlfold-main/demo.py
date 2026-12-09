import cv2
import numpy as np

def convert2lowVersion(seg):
    hversion=['None' ,
    'Roads' ,
    'Sidewalks' ,
    'Buildings' ,
    'Walls' ,
    'Fences' ,
    'Poles' ,
    'TrafficLight' ,
    'TrafficSigns' ,
    'Vegetation' ,
    'Terrain' ,
    'Sky' ,
    'Pedestrians' ,
    'Rider' ,
    'Car' ,
    'Truck' ,
    'Bus' ,
    'Train' ,
    'Motorcycle' ,
    'Bicycle' ,
    'Static' ,
    'Dynamic' ,
    'Other' ,
    'Water' ,
    'RoadLines' ,
    'Ground' ,
    'Bridge' ,
    'RailTrack' ,
    'GuardRail' ,]



    lversion=['None' ,
    'Buildings' ,
    'Fences' ,
    'Other' ,
    'Pedestrians' ,
    'Poles' ,
    'RoadLines' ,
    'Roads' ,
    'Sidewalks' ,
    'TrafficSigns' ,
    'Vegetation' ,
    'Vehicles' ,
    'Walls' ,
    'Sky' ,
    'Ground' ,
    'Bridge' ,
    'RailTrack' ,
    'GuardRail' ,
    'TrafficLight' ,
    'Static' ,
    'Dynamic' ,
    'Water' ,
    'Terrain' ,]

    dict={}
    output_mapping=[]
    for id, n in enumerate(hversion):
        if n in lversion:
            dict[id]=lversion.index(n)
            output_mapping.append(lversion.index(n))
        elif n in ['Rider']:
            dict[id]=4
            output_mapping.append(4)
        elif n in ['Car','Truck','Bus','Train','Motorcycle','Bicycle']:
            dict[id]=10
            output_mapping.append(10)
        else:
            dict[id] = 0
            output_mapping.append(0)
            print(n)
    # print(dict,len(dict.keys()))
    output_mapping=np.array(output_mapping)
    print(output_mapping)

    new_mapped_seg = output_mapping[seg]
    return new_mapped_seg.astype(np.uint8)


im1=cv2.imread('segv12.png',cv2.IMREAD_UNCHANGED)
im2=cv2.imread('seg15.png',cv2.IMREAD_UNCHANGED)

im2=convert2lowVersion(im2)

# print(im1.shape,im2.shape)
cv2.imshow('im1',im1*80)
cv2.imshow('im2',im2*80)
cv2.waitKey()