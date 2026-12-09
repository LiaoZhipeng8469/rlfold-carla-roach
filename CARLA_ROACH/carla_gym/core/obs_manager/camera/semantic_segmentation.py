import numpy as np
import copy
import weakref
import carla
from queue import Queue, Empty
from gym import spaces

from carla_gym.core.obs_manager.obs_manager import ObsManagerBase
from carla import ColorConverter as cc
import cv2

def segtocolor(seg):
    palette = {
        0: (0, 255, 0),  # black
        1: (128, 128, 128),  # grey
        2: (60, 245, 210),  # lime
        3: (40, 110, 170),  # brown
        4: (128, 128, 128), # grey
        5: (75, 180, 60),  # green
        6: (240, 240, 70),  # cyan
        7: (255, 255, 255),  # white
        8: (170, 255, 195),  # mint
        9: (128, 128, 0),  # olive
        10: (255, 0, 0),  # coral
        11: (0, 0, 255),  # navy
        # 12: (128, 128, 128),  # grey
        # 13: (255, 255, 255),  # white
        }

    colored_semantic = np.zeros((seg.shape[0], seg.shape[1], 3), dtype=np.uint8)

    for label, color in palette.items():
        colored_semantic[(seg) == label] = color

    return colored_semantic

class ObsManager(ObsManagerBase):
    def __init__(self, obs_configs):

        self._sensor_type = 'camera.semantic_segmentation'

        self._height = obs_configs['height']
        self._width = obs_configs['width']
        self._fov = obs_configs['fov']
        self._channels = 1 # 4
        self._distort_images = obs_configs['distort_images']

        self.label_nums = obs_configs.get('label_nums', None)  # default 19 classes in carla

        self.id_cls_label = {None: None,
                            #  19: np.array([5, 6, 1, 9, 2,
                            #                4,10,10, 7, 7,
                            #                0, 3, 3, 8, 8,
                            #                8, 8, 8, 8, 255]),
                             11: np.array([-1, 1, 2, 0, 9,
                                            4, 5, 5, 6, 7,
                                           10, 3, 8, 0,-1,
                                            -1,-1,-1,8,-1,
                                            -1,-1, 7])+1}[self.label_nums]
        

        location = carla.Location(
            x=float(obs_configs['location'][0]),
            y=float(obs_configs['location'][1]),
            z=float(obs_configs['location'][2]))
        rotation = carla.Rotation(
            roll=float(obs_configs['rotation'][0]),
            pitch=float(obs_configs['rotation'][1]),
            yaw=float(obs_configs['rotation'][2]))

        self._camera_transform = carla.Transform(location, rotation)

        self._sensor = None
        self._queue_timeout = 10.0
        self._image_queue = None

        super(ObsManager, self).__init__()

    def _define_obs_space(self):

        # self.obs_space = spaces.Dict({
        #     'frame': spaces.Discrete(2**32-1),
        #     'data': spaces.Box(
        #         low=0, high=255, shape=(self._height, self._width, self._channels), dtype=np.uint8)
        # })

        self.obs_space = spaces.Dict({
            'frame': spaces.Discrete(2**32-1),
            'data': spaces.Box(
                low=0, high=11, shape=(self._height, self._width), dtype=np.uint8)
        })

    def attach_ego_vehicle(self, parent_actor):
        self._image_queue = Queue()

        self._world = parent_actor.vehicle.get_world()

        bp = self._world.get_blueprint_library().find(f"sensor.{self._sensor_type}")
        bp.set_attribute('image_size_x', str(self._width))
        bp.set_attribute('image_size_y', str(self._height))
        bp.set_attribute('fov', str(self._fov))
        
        if self._distort_images:
            # set in leaderboard
            bp.set_attribute('lens_circle_multiplier', str(3.0))
            bp.set_attribute('lens_circle_falloff', str(3.0))
            bp.set_attribute('chromatic_aberration_intensity', str(0.5))
            bp.set_attribute('chromatic_aberration_offset', str(0))

        self._sensor = self._world.spawn_actor(bp, self._camera_transform, attach_to=parent_actor.vehicle)
        weak_self = weakref.ref(self)
        self._sensor.listen(lambda image: self._parse_image(weak_self, image))

    def get_observation(self):
        snap_shot = self._world.get_snapshot()
        assert self._image_queue.qsize() <= 1

        try: 
            frame, data = self._image_queue.get(True, self._queue_timeout)
            assert snap_shot.frame == frame
        except Empty:
            raise Exception('Semantic Image sensor took too long!')

        obs = {'frame': frame,
               'data': data}

        return obs

    def clean(self):
        if self._sensor and self._sensor.is_alive:
            self._sensor.stop()
            self._sensor.destroy()
        self._sensor = None
        self._world = None

        self._image_queue = None

    @staticmethod
    def _parse_image(weak_self, carla_image):
        self = weak_self()
        
        # new line following PythonAPI examples. (danc)
        carla_image.convert(cc.Raw)
        np_img = np.frombuffer(carla_image.raw_data, dtype=np.dtype("uint8"))
        np_img = copy.deepcopy(np_img)

        np_img = np.reshape(np_img, (carla_image.height, carla_image.width, 4))
        # np_img = np_img[:, :, :3]
        np_img = np_img[:, :, 2]

        if self.id_cls_label is not None:
            np_img = self.id_cls_label[np.array(np_img)]


        self._image_queue.put((carla_image.frame, np_img))
