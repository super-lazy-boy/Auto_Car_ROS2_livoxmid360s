#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Path
from nav_msgs.srv import GetPlan
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2
import math
import numpy as np
from std_msgs.msg import String
import json
import math

class LocalNavigator(Node):
    def __init__(self):
        super().__init__('local_navigator_node')
        
        # 参数配置
        self.declare_parameter('max_speed_x', 1.0) # 最大前进速度，FW-mid最高约1.5m/s
        self.declare_parameter('max_speed_y', 0.5) # 最大横移速度
        self.declare_parameter('max_yaw_rate', 1.0)
        self.declare_parameter('robot_radius', 0.4) # FW-mid 对角线一半约0.45m
        self.declare_parameter('ground_filter_z', 0.15) # 滤除离地15cm以下的点(雷达打到地面的噪点)
        
        self.max_v = self.get_parameter('max_speed_x').value
        self.max_vy = self.get_parameter('max_speed_y').value
        self.max_w = self.get_parameter('max_yaw_rate').value
        self.r_radius = self.get_parameter('robot_radius').value
        self.ground_z = self.get_parameter('ground_filter_z').value
        
        # ROS 2 接口
        self.cmd_pub = self.create_publisher(String, '/fw_mid/command_dict', 10)
        self.goal_sub = self.create_subscription(PoseStamped, '/goal_pose', self.goal_cb, 1)
        # 订阅经过TF转换到 base_link 下的点云（这里为了简化示例直接处理原始点云逻辑）
        self.pc_sub = self.create_subscription(PointCloud2, '/lidar_points', self.pointcloud_cb, 10)
        
        # 客户端：调用之前写的 A* 全局规划服务
        self.plan_client = self.create_client(GetPlan, '/astar_planner_node/get_plan')
        
        # 状态机变量 (Stage 5)
        self.state = "WAITING" # WAITING, PLANNING, NAVIGATING, RECOVERY
        self.global_path = []
        self.current_pose = (0.0, 0.0, 0.0) # 假设的实时位姿 (x, y, yaw)，实际应来自 /odom
        self.obstacles = [] # 实时动态障碍物列表
        
        self.create_timer(0.1, self.control_loop) # 10Hz 局部控制循环
        self.get_logger().info("全向局部导航器已启动，等待终点目标...")

    # ================= Stage 3: 感知与雷达倾斜过滤 =================
    def pointcloud_cb(self, msg):
        """
        处理倾斜雷达的数据。
        假设外部已经通过 TF 将点云转换到了 base_link (车体坐标系)。
        我们需要过滤掉打到地面的点 (Z < ground_z)。
        """
        obs_list = []
        # 读取点云的 X, Y, Z 坐标
        for p in pc2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True):
            # FW-mid 底盘离地间隙较高，去除地面噪点
            if p[2] > self.ground_z: 
                obs_list.append((p[0], p[1]))
        self.obstacles = obs_list

    # ================= 目标接收与规划请求 =================
    def goal_cb(self, msg):
        self.get_logger().info("接收到新目标，准备请求全局路径...")
        self.state = "PLANNING"
        self.request_global_plan(msg)

    def request_global_plan(self, goal_pose):
        while not self.plan_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().warn("等待全局规划服务...")
            
        req = GetPlan.Request()
        # 填充起点 (实际应使用小车当前真实位姿)
        req.start.pose.position.x = self.current_pose[0]
        req.start.pose.position.y = self.current_pose[1]
        req.goal = goal_pose
        
        future = self.plan_client.call_async(req)
        future.add_done_callback(self.plan_response_cb)

    def plan_response_cb(self, future):
        try:
            response = future.result()
            if len(response.plan.poses) > 0:
                self.global_path = [(p.pose.position.x, p.pose.position.y) for p in response.plan.poses]
                self.state = "NAVIGATING"
                self.get_logger().info(f"全局路径获取成功，开始局部导航！路点数:{len(self.global_path)}")
            else:
                self.state = "WAITING"
                self.get_logger().error("全局规划失败！")
        except Exception as e:
            self.get_logger().error(f"服务调用异常: {e}")

    # ================= Stage 5: 状态机与主控制循环 =================
    def control_loop(self):
        if self.state == "WAITING":
            self.publish_cmd(0.0, 0.0, 0.0)
            return
            
        if self.state == "NAVIGATING":
            # 如果到达终点
            if len(self.global_path) < 2:
                self.get_logger().info("已到达目的地！")
                self.publish_cmd(0.0, 0.0, 0.0)
                self.state = "WAITING"
                return
                
            # 获取局部前瞻目标点 (Lookahead point)
            target = self.global_path[min(5, len(self.global_path)-1)] 
            
            # 执行 DWA 局部避障算法
            vx, vy, w = self.dwa_compute_velocity(target)
            
            # Stage 5 恢复行为：如果找不到安全速度，则触发横移避让或后退
            if vx == 0.0 and vy == 0.0 and w == 0.0:
                self.get_logger().warn("前方受阻！触发恢复行为：尝试纯横移绕开...")
                self.publish_cmd(0.0, 0.2, 0.0) # FW-mid 支持横移
            else:
                self.publish_cmd(vx, vy, w)
                
            # 简单模拟：假设小车向目标移动了一步，剔除已走过的路点
            dist_to_target = math.hypot(target[0] - self.current_pose[0], target[1] - self.current_pose[1])
            if dist_to_target < 0.2:
                self.global_path = self.global_path[1:]

    # ================= Stage 4: DWA 局部路径规划 (全向版) =================
    def dwa_compute_velocity(self, target):
        """
        简化的全向 DWA (Dynamic Window Approach) 算法。
        考虑到 FW-mid 可以横移，我们在 (Vx, Vy, Omega) 空间内采样。
        """
        best_score = -float('inf')
        best_cmd = (0.0, 0.0, 0.0)
        
        # 在允许的速度窗口内采样
        v_samples = np.linspace(0, self.max_v, 5)
        vy_samples = np.linspace(-self.max_vy, self.max_vy, 3) # 加入横移采样
        w_samples = np.linspace(-self.max_w, self.max_w, 5)
        
        for vx in v_samples:
            for vy in vy_samples:
                for w in w_samples:
                    # 模拟未来轨迹
                    trajectory = self.simulate_trajectory(vx, vy, w, time=2.0)
                    
                    # 1. 碰撞检测 (如果有轨迹点打入障碍物半径内，直接淘汰)
                    if self.check_collision(trajectory):
                        continue
                        
                    # 2. 目标朝向得分 (越靠近局部目标得分越高)
                    end_pose = trajectory[-1]
                    heading_score = -math.hypot(target[0] - end_pose[0], target[1] - end_pose[1])
                    
                    # 3. 速度得分 (鼓励小车跑得快)
                    speed_score = math.hypot(vx, vy)
                    
                    total_score = heading_score * 1.0 + speed_score * 0.5
                    if total_score > best_score:
                        best_score = total_score
                        best_cmd = (vx, vy, w)
                        
        return best_cmd

    def simulate_trajectory(self, vx, vy, w, time, dt=0.1):
        """ 模拟全向运动学轨迹 """
        traj = []
        x, y, theta = self.current_pose
        for _ in np.arange(0, time, dt):
            # 引入车辆横移运动学
            x += (vx * math.cos(theta) - vy * math.sin(theta)) * dt
            y += (vx * math.sin(theta) + vy * math.cos(theta)) * dt
            theta += w * dt
            traj.append((x, y))
        return traj

    def check_collision(self, trajectory):
        """ 检查轨迹是否与感知到的动态障碍物碰撞 """
        if not self.obstacles: return False
        for p in trajectory:
            for obs in self.obstacles:
                if math.hypot(p[0] - obs[0], p[1] - obs[1]) < self.r_radius:
                    return True
        return False

    def publish_cmd(self, vx, vy, w_rad):
        """
        向底层 fw_mid_ctrl 发布字典指令
        """
        # 如果局部规划输出 0，说明遇到问题或到达终点，切换到驻车模式 (01)
        if vx == 0.0 and vy == 0.0 and w_rad == 0.0:
            gear = 1  # 驻车档[cite: 1]
        # 如果存在横移速度，切换到横移模式 (08)[cite: 1]
        elif abs(vy) > 0.01:
            gear = 8
        # 正常行驶，切换到4T4D模式 (06)[cite: 1]
        else:
            gear = 6
            
        # 注意：算法输出的角速度通常是 rad/s，但底盘手册要求的是 度/秒 (°/s)[cite: 1]
        w_deg = math.degrees(w_rad) 

        # 构建字典
        cmd_dict = {
            "gear": gear,
            "vx": round(vx, 3),
            "vy": round(vy, 3),
            "wz": round(w_deg, 2)
        }
        
        # 打包成 JSON 字符串发布
        msg = String()
        msg.data = json.dumps(cmd_dict)
        self.cmd_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = LocalNavigator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()