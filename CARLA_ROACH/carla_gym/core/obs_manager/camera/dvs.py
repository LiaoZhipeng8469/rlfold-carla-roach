import numpy as np
import copy
import weakref
import carla
from queue import Queue, Empty
from gym import spaces
from collections import deque
import cv2

from carla_gym.core.obs_manager.obs_manager import ObsManagerBase


class ObsManager(ObsManagerBase):
    """
    DVS (Dynamic Vision Sensor) camera observer manager for CARLA
    Template configs:
    obs_configs = {
        "module": "camera.dvs",
        "location": [-5.5, 0, 2.8],
        "rotation": [0, -15, 0],
        "width": 346,      # DVS typical resolution
        "height": 260,     # DVS typical resolution
        "positive_threshold": 0.3,
        "negative_threshold": 0.3,
        "sigma_positive_threshold": 0.0,
        "sigma_negative_threshold": 0.0,
        "refractory_period_ns": 0,
        "use_log": True,
        "events_time_window": 100000,  # 100ms time window for events accumulation
        "max_events_per_frame": 50000  # maximum events to process per frame
    }
    """

    def __init__(self, obs_configs):
        self._sensor_type = 'camera.dvs'

        self._height = obs_configs['height']
        self._width = obs_configs['width']
        self._channels = 2  # For DVS: [positive_events, negative_events]

        # DVS specific parameters
        self._positive_threshold = obs_configs.get('positive_threshold', 0.3)
        self._negative_threshold = obs_configs.get('negative_threshold', 0.3)
        self._sigma_positive_threshold = obs_configs.get('sigma_positive_threshold', 0.0)
        self._sigma_negative_threshold = obs_configs.get('sigma_negative_threshold', 0.0)
        self._refractory_period_ns = obs_configs.get('refractory_period_ns', 0)
        self._use_log = obs_configs.get('use_log', True)
        self._events_time_window = obs_configs.get('events_time_window', 100000)  # 100ms
        self._max_events_per_frame = obs_configs.get('max_events_per_frame', 50000)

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
        self._events_queue = Queue()
        self._last_timestamp = 0
        self._event_buffer = deque(maxlen=10000)  # Buffer for recent events

        super(ObsManager, self).__init__()

    def _define_obs_space(self):
        # For DVS, we return accumulated events as an image and also raw events data
        self.obs_space = spaces.Dict({
            'frame': spaces.Discrete(2**32-1),
            'accumulated_image': spaces.Box(
                low=0, high=255, shape=(self._height, self._width, 3), dtype=np.uint8),
            'events_count': spaces.Discrete(self._max_events_per_frame),
            'timestamp': spaces.Discrete(2**64-1)
        })

    def attach_ego_vehicle(self, parent_actor):
        init_image = np.zeros([self._height, self._width, 3], dtype=np.uint8)
        self._events_queue = Queue()
        self._event_buffer.clear()

        self._world = parent_actor.vehicle.get_world()

        bp = self._world.get_blueprint_library().find("sensor." + self._sensor_type)
        bp.set_attribute('image_size_x', str(self._width))
        bp.set_attribute('image_size_y', str(self._height))
        
        # Set DVS specific parameters
        bp.set_attribute('positive_threshold', str(self._positive_threshold))
        bp.set_attribute('negative_threshold', str(self._negative_threshold))
        bp.set_attribute('sigma_positive_threshold', str(self._sigma_positive_threshold))
        bp.set_attribute('sigma_negative_threshold', str(self._sigma_negative_threshold))
        bp.set_attribute('refractory_period_ns', str(self._refractory_period_ns))
        bp.set_attribute('use_log', str(self._use_log))

        self._sensor = self._world.spawn_actor(bp, self._camera_transform, attach_to=parent_actor.vehicle)
        weak_self = weakref.ref(self)
        self._sensor.listen(lambda data: self._parse_dvs_events(weak_self, data))

    def get_observation(self):
        snap_shot = self._world.get_snapshot()
        
        try:
            # Get events from queue
            events_data = self._events_queue.get(True, self._queue_timeout)
            frame, events, timestamp = events_data
            
            # Accumulate events into an image
            accumulated_image = self._accumulate_events(events)
            
            obs = {
                'frame': frame,
                'accumulated_image': accumulated_image,
                'events_count': len(events),
                'timestamp': timestamp
            }
            
            return obs
            
        except Empty:
            # Return empty observation if no events
            return {
                'frame': snap_shot.frame,
                'accumulated_image': np.zeros([self._height, self._width, 3], dtype=np.uint8),
                'events_count': 0,
                'timestamp': snap_shot.timestamp.platform_timestamp
            }

    def clean(self):
        if self._sensor and self._sensor.is_alive:
            self._sensor.stop()
            self._sensor.destroy()
        self._sensor = None
        self._world = None
        self._events_queue = None
        self._event_buffer.clear()

    @staticmethod
    def _parse_dvs_events(weak_self, carla_dvs_data):
        self = weak_self()
        if not self:
            return

        # Parse DVS events from CARLA
        events = []
        for event in carla_dvs_data:
            events.append({
                'x': event.x,
                'y': event.y,
                'polarity': event.polarity,  # True for positive, False for negative
                'timestamp': event.timestamp
            })

        # Put events in queue for processing
        self._events_queue.put((carla_dvs_data.frame, events, carla_dvs_data.timestamp))

    def _accumulate_events(self, events):
        """
        Accumulate DVS events into a visualizable image
        """
        # Create empty images for positive and negative events
        positive_events = np.zeros((self._height, self._width), dtype=np.uint8)
        negative_events = np.zeros((self._height, self._width), dtype=np.uint8)
        
        # Count events per pixel
        for event in events:
            x, y = event['x'], event['y']
            if 0 <= x < self._width and 0 <= y < self._height:
                if event['polarity']:  # Positive event (brightness increase)
                    positive_events[y, x] = min(positive_events[y, x] + 64, 255)
                else:  # Negative event (brightness decrease)
                    negative_events[y, x] = min(negative_events[y, x] + 64, 255)
        
        # Create RGB image: red for positive, blue for negative, white for both
        rgb_image = np.zeros((self._height, self._width, 3), dtype=np.uint8)
        
        # Positive events (red channel)
        rgb_image[:, :, 0] = positive_events
        
        # Negative events (blue channel)
        rgb_image[:, :, 2] = negative_events
        
        # Areas with both types of events (white)
        both_events = np.logical_and(positive_events > 0, negative_events > 0)
        rgb_image[both_events, 0] = 255  # Red
        rgb_image[both_events, 1] = 255  # Green
        rgb_image[both_events, 2] = 255  # Blue
        
        return rgb_image

    def get_raw_events(self, time_window=None):
        """
        Get raw events data for the specified time window
        """
        if time_window is None:
            time_window = self._events_time_window
        
        current_time = self._world.get_snapshot().timestamp.platform_timestamp
        recent_events = []
        
        for event in self._event_buffer:
            if current_time - event['timestamp'] <= time_window:
                recent_events.append(event)
        
        return recent_events

    def get_event_statistics(self):
        """
        Get statistics about recent events
        """
        recent_events = list(self._event_buffer)
        if not recent_events:
            return {
                'total_events': 0,
                'positive_events': 0,
                'negative_events': 0,
                'event_rate': 0.0
            }
        
        positive_count = sum(1 for e in recent_events if e['polarity'])
        negative_count = len(recent_events) - positive_count
        
        # Calculate event rate (events per second)
        time_span = max(1, recent_events[-1]['timestamp'] - recent_events[0]['timestamp'])
        event_rate = len(recent_events) / (time_span / 1e9)  # Convert ns to seconds
        
        return {
            'total_events': len(recent_events),
            'positive_events': positive_count,
            'negative_events': negative_count,
            'event_rate': event_rate
        }


# Additional utility class for event processing
class DVSEventProcessor:
    """Utility class for processing DVS events"""
    
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.event_history = deque(maxlen=100000)
    
    def add_events(self, events):
        """Add new events to history"""
        self.event_history.extend(events)
    
    def generate_event_frame(self, time_window=100000):
        """Generate accumulated event frame for the given time window"""
        current_time = self.event_history[-1]['timestamp'] if self.event_history else 0
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        for event in self.event_history:
            if current_time - event['timestamp'] <= time_window:
                x, y = event['x'], event['y']
                if 0 <= x < self.width and 0 <= y < self.height:
                    if event['polarity']:
                        frame[y, x, 0] = 255  # Red for positive
                    else:
                        frame[y, x, 2] = 255  # Blue for negative
        
        return frame
    
    def clear_history(self):
        """Clear event history"""
        self.event_history.clear()