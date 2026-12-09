import carla
import time
import queue
import numpy as np
from PIL import Image
import cv2

def demo0910():
    try:
        # 连接到CARLA服务器
        client = carla.Client('localhost', 2000)
        client.set_timeout(10.0)

        available_maps = client.get_available_maps()
        print(f"可用地图: {available_maps}")

        client.load_world('Town01')
        
        # 获取世界对象
        world = client.get_world()
        
        # 设置同步模式
        original_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        world.apply_settings(settings)
        
        # 获取蓝图库 - 0.9.10的正确方式
        blueprint_library = world.get_blueprint_library()
        
        # 创建图像队列
        image_queue = queue.Queue()
        actor_list = []

        # 相机回调函数
        def camera_callback(image):
            image_queue.put(image)

        # 1. 选择车辆生成点
        spawn_points = world.get_map().get_spawn_points()
        vehicle_spawn_point = spawn_points[0]
        
        # 2. 生成主车
        vehicle_bp = blueprint_library.filter('model3')[0]  # 0.9.10使用filter而不是find
        vehicle = world.spawn_actor(vehicle_bp, vehicle_spawn_point)
        actor_list.append(vehicle)
        print("Vehicle spawned")
        
        # 3. 设置相机
        camera_bp = blueprint_library.find('sensor.camera.rgb')
        # 设置相机属性
        camera_bp.set_attribute('image_size_x', '800')
        camera_bp.set_attribute('image_size_y', '600')
        camera_bp.set_attribute('fov', '90')
        
        camera_transform = carla.Transform(carla.Location(x=1.5, z=2.4))
        camera = world.spawn_actor(camera_bp, camera_transform, attach_to=vehicle)
        camera.listen(camera_callback)
        actor_list.append(camera)
        print("Camera attached")

        # 4. 生成行人
        walker_bp = blueprint_library.filter('walker.pedestrian.0001')[0]
        
        # 行人生成位置：车辆前方右侧，稍微隐藏
        walker_location = carla.Location(
            x=vehicle_spawn_point.location.x + 15,
            y=vehicle_spawn_point.location.y + 4,
            z=vehicle_spawn_point.location.z + 1
        )
        walker_rotation = carla.Rotation()
        walker_spawn_point = carla.Transform(walker_location, walker_rotation)
        
        walker = world.spawn_actor(walker_bp, walker_spawn_point)
        actor_list.append(walker)
        print("Walker spawned")

        # 5. 第一阶段：车辆正常行驶
        print("Phase 1: Normal driving")
        vehicle.set_autopilot(True)
        
        for i in range(30):  # 运行30帧
            world.tick()
            time.sleep(0.05)
        
        # 获取正常行驶的图像
        while not image_queue.empty():
            image_data = image_queue.get_nowait()
        
        # 确保获取到一帧图像
        world.tick()
        time.sleep(0.1)
        
        try:
            image_data = image_queue.get(timeout=2.0)
            array = np.frombuffer(image_data.raw_data, dtype=np.dtype("uint8"))
            array = np.reshape(array, (image_data.height, image_data.width, 4))
            array = array[:, :, :3]  # 移除alpha通道
            array = array[:, :, ::-1]  # BGR to RGB
            cv2.imwrite('ppt_1_normal_driving.png', array)
            print("Saved: Normal driving image")
        except queue.Empty:
            print("Failed to get normal driving image")

        # 6. 第二阶段：行人突然闯入
        print("Phase 2: Pedestrian intrusion")
        
        # 在0.9.10中，我们需要手动控制行人移动
        # 设置行人的目标位置（道路另一侧）
        target_location = carla.Location(
            x=walker_location.x,
            y=walker_location.y - 8,  # 横穿马路
            z=walker_location.z
        )

        # 手动移动行人模拟闯入
        for i in range(25):  # 25帧的时间让行人移动
            # 计算移动向量
            current_location = walker.get_location()
            direction = target_location - current_location
            direction_length = (direction.x**2 + direction.y**2 + direction.z**2)**0.5
            
            if direction_length > 0.1:  # 如果还没到达目标
                # 标准化方向向量并乘以速度
                speed = 0.1
                move_vector = carla.Location(
                    x=direction.x/direction_length * speed,
                    y=direction.y/direction_length * speed,
                    z=0
                )
                new_location = current_location + move_vector
                walker.set_location(new_location)
            
            world.tick()
            time.sleep(0.05)
            
            # 在第15帧左右保存图像（行人正好在路中间）
            if i == 15:
                try:
                    # 清空队列并获取最新帧
                    while not image_queue.empty():
                        image_data = image_queue.get_nowait()
                    
                    image_data = image_queue.get(timeout=2.0)
                    array = np.frombuffer(image_data.raw_data, dtype=np.dtype("uint8"))
                    array = np.reshape(array, (image_data.height, image_data.width, 4))
                    array = array[:, :, :3]
                    array = array[:, :, ::-1]
                    
                    # 添加文本标注
                    img_with_text = array.copy()
                    cv2.putText(img_with_text, 'DANGER: Pedestrian!', (50, 50), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    
                    cv2.imwrite('ppt_2_pedestrian_intrusion.png', img_with_text)
                    print("Saved: Pedestrian intrusion image")
                    
                except queue.Empty:
                    print("Failed to get pedestrian intrusion image")

        # 7. 保存俯视图
        print("Saving top-down view...")
        # 移动观察者到高空
        spectator = world.get_spectator()
        top_down_transform = carla.Transform(
            vehicle.get_location() + carla.Location(z=25),
            carla.Rotation(pitch=-90)
        )
        spectator.set_transform(top_down_transform)
        
        world.tick()
        time.sleep(0.5)
        
        # 俯视图需要另外的相机或者截图，这里我们简单保存当前视角
        try:
            image_data = image_queue.get(timeout=2.0)
            array = np.frombuffer(image_data.raw_data, dtype=np.dtype("uint8"))
            array = np.reshape(array, (image_data.height, image_data.width, 4))
            array = array[:, :, :3]
            array = array[:, :, ::-1]
            cv2.imwrite('ppt_3_overview.png', array)
            print("Saved: Overview image")
        except queue.Empty:
            print("Failed to get overview image")

    finally:
        # 清理
        print("Cleaning up...")
        world.apply_settings(original_settings)
        
        # 先停止相机
        if 'camera' in locals() and camera.is_alive:
            camera.stop()
        
        # 销毁所有actor
        for actor in actor_list:
            if actor.is_alive:
                actor.destroy()
        
        print("Demo completed! Check the generated images:")
        print("1. ppt_1_normal_driving.png - Normal driving")
        print("2. ppt_2_pedestrian_intrusion.png - Pedestrian intrusion")
        print("3. ppt_3_overview.png - Top-down overview")


if __name__ == '__main__':

    demo0910()

    # host = "127.0.0.1"
    # port = 2000
    # try:
    #     client = carla.Client(host, port)
    #     client.set_timeout(60.0)
    # except RuntimeError as re:
    #     if "timeout" not in str(re) and "time-out" not in str(re):
    #         print("Could not connect to Carla server because:", re)
    #     client = None


    # client = client
    # world = client.get_world()
    # # 设置同步模式以确保精确控制（关键！）
    # original_settings = world.get_settings()
    # settings = world.get_settings()
    # settings.synchronous_mode = True
    # settings.fixed_delta_seconds = 0.05
    # world.apply_settings(settings)

    # # 获取蓝图库
    # blueprint_library = world.get_blueprint_library

    # # 创建一个图像队列来存储相机数据
    # image_queue = queue.Queue()

    # # 清理函数，用于在脚本结束时清理所有actor
    # def cleanup():
    #     print("Cleaning up actors...")
    #     world.apply_settings(original_settings)
    #     for actor in actor_list:
    #         if actor.is_alive:
    #             actor.destroy()
    #     print("Done!")


    # actor_list = []

    # # 1. 生成一辆主车（Ego Vehicle）
    # vehicle_bp = blueprint_library.find('vehicle.tesla.model3')
    # # 选择一个合适的初始位置
    # spawn_point = world.get_map().get_spawn_points()[10]  # 可以换一个点
    # vehicle = world.spawn_actor(vehicle_bp, spawn_point)
    # actor_list.append(vehicle)
    # vehicle.set_autopilot(True)  # 让车先自己开

    # # 2. 生成一个行人
    # walker_bp = blueprint_library.find('walker.pedestrian.0001')
    # # 初始位置：将行人隐藏在路边的一栋建筑或车辆后面
    # walker_spawn_point = carla.Transform(
    #     carla.Location(x=spawn_point.location.x + 20, y=spawn_point.location.y + 5, z=spawn_point.location.z + 1),
    #     carla.Rotation())
    # walker = world.spawn_actor(walker_bp, walker_spawn_point)
    # actor_list.append(walker)
    # # 先让行人静止不动
    # walker_controller_bp = blueprint_library.find('controller.ai.walker')
    # walker_controller = world.spawn_actor(walker_controller_bp, walker_spawn_point, walker)
    # actor_list.append(walker_controller)
    # walker_controller.start()
    # walker_controller.go_to_location(walker_spawn_point.location)  # 目标点就是当前点，等于静止

    # # 3. 设置相机（主角的视角）
    # camera_bp = blueprint_library.find('sensor.camera.rgb')
    # # 将相机安装在车辆的前挡风玻璃位置
    # camera_transform = carla.Transform(carla.Location(x=1.5, z=2.4))
    # camera = world.spawn_actor(camera_bp, camera_transform, attach_to=vehicle)
    # actor_list.append(camera)

    # # 相机回调函数，将图像放入队列
    # def camera_callback(image):
    #     image_queue.put(image)

    # camera.listen(camera_callback)

    # try:
    #     # 阶段一：捕获“正常行驶”画面 (PPT第1张)
    #     for i in range(20):  # 让仿真运行一段时间
    #         world.tick()
    #         time.sleep(0.05)

    #     # 从队列中获取最新一帧作为“正常情况”的图片
    #     while not image_queue.empty():
    #         image_data = image_queue.get()
    #     # 保存图像
    #     array = np.frombuffer(image_data.raw_data, dtype=np.dtype("uint8"))
    #     array = np.reshape(array, (image_data.height, image_data.width, 4))
    #     array = array[:, :, :3]  # 去掉Alpha通道，保留RGB
    #     array = array[:, :, ::-1]  # 从BGR转换为RGB
    #     cv2.imwrite('ppt_1_normal_driving.png', array)
    #     print("Saved: 'Normal Driving' image")

    #     # 阶段二：让行人突然闯入 (PPT第2,3张)
    #     # 设置行人的目标点为道路另一侧，使其横穿马路
    #     target_location = carla.Location(x=walker_spawn_point.location.x,
    #                                      y=walker_spawn_point.location.y - 10,  # 横穿马路
    #                                      z=walker_spawn_point.location.z)
    #     walker_controller.go_to_location(target_location)

    #     # 让仿真运行几帧，直到行人进入相机视野的最佳位置
    #     for i in range(15):
    #         world.tick()
    #         time.sleep(0.05)
    #         # 我们可以实时检查行人的位置，但这里简单用循环控制时机

    #     # 捕获“危险瞬间”的特写 (PPT第2,3张)
    #     # 清空队列，只取最后一帧
    #     while not image_queue.empty():
    #         image_data = image_queue.get()

    #     array = np.frombuffer(image_data.raw_data, dtype=np.dtype("uint8"))
    #     array = np.reshape(array, (image_data.height, image_data.width, 4))
    #     array = array[:, :, :3]
    #     array = array[:, :, ::-1]
    #     cv2.imwrite('ppt_2_pedestrian_intrusion.png', array)
    #     print("Saved: 'Pedestrian Intrusion' image")

    #     # （可选）阶段三：俯视视角
    #     # 生成一个高空俯视相机
    #     spectator = world.get_spectator()
    #     # 设置俯视的变换（位置在高空，旋转朝下）
    #     top_down_transform = carla.Transform(vehicle.get_location() + carla.Location(z=30),
    #                                          carla.Rotation(pitch=-90))
    #     spectator.set_transform(top_down_transform)
    #     world.tick()
    #     time.sleep(1)
    #     # 使用spectator的截图功能或再生成一个相机来保存俯视图
    #     # 这里简单起见，我们可以用同样的相机队列方式，但需要再生成一个俯视相机
    #     # 更简单的方法：直接使用CARLA的`world.wait_for_tick()`后截取屏幕，但需要图形界面

    # finally:
    #     # 确保无论如何都执行清理
    #     cleanup()
