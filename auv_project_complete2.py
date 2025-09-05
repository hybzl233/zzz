#!/bin/bash
# 创建项目结构和所有文件的脚本
# 运行: bash create_auv_project.sh

# 创建项目目录结构
mkdir -p auv_project/{configs,src/{simulator,perception,planners,safety,irl,utils,experiments},results,scripts}

# ==================== README.md ====================
cat > auv_project/README.md << 'EOF'
# AUV 智能决策系统

基于积分强化学习(IRL)的AUV路径规划与欠驱动控制融合系统

## 系统架构
- **全局规划**: RRT* + 带硬约束的二阶CHOMP
- **局部规划**: 基于有限感知的MPPI/iLQR
- **安全保障**: CBF-QP安全滤波器
- **智能控制**: IRL策略网络实现路径跟踪

## 安装依赖
```bash
pip install -r requirements.txt
```

## 运行
```bash
# 训练IRL控制器
python src/experiments/train_irl.py

# 测试完整流程
python src/experiments/test_pipeline.py
```
EOF

# ==================== requirements.txt ====================
cat > auv_project/requirements.txt << 'EOF'
numpy>=1.21.0
scipy>=1.7.0
matplotlib>=3.4.0
torch>=1.9.0
pyyaml>=5.4.0
cvxpy>=1.2.0
open3d>=0.13.0
tqdm>=4.62.0
tensorboard>=2.7.0
EOF

# ==================== src/utils/common.py ====================
cat > auv_project/src/utils/common.py << 'EOF'
"""
通用工具函数、日志记录和可视化功能
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import logging
from datetime import datetime
import os
from typing import List, Dict, Optional, Tuple
import yaml

def setup_logger(name: str, log_file: str, level=logging.INFO):
    """设置日志记录器"""
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    handler = logging.FileHandler(log_file)
    handler.setFormatter(formatter)
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(handler)
    
    # 添加控制台输出
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)
    
    return logger

def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def save_results(data: dict, results_dir: str, experiment_name: str):
    """保存实验结果"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{experiment_name}_{timestamp}.npz"
    filepath = os.path.join(results_dir, filename)
    
    os.makedirs(results_dir, exist_ok=True)
    np.savez_compressed(filepath, **data)
    
    return filepath

class Visualizer:
    """可视化工具类"""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        self.figsize = figsize
        
    def plot_trajectory_3d(self, trajectory: np.ndarray, 
                          obstacles: Optional[List] = None,
                          title: str = "3D轨迹"):
        """绘制3D轨迹"""
        fig = plt.figure(figsize=self.figsize)
        ax = fig.add_subplot(111, projection='3d')
        
        # 绘制轨迹
        ax.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], 
                'b-', linewidth=2, label='轨迹')
        ax.scatter(trajectory[0, 0], trajectory[0, 1], trajectory[0, 2], 
                  c='g', s=100, label='起点')
        ax.scatter(trajectory[-1, 0], trajectory[-1, 1], trajectory[-1, 2], 
                  c='r', s=100, label='终点')
        
        # 绘制障碍物
        if obstacles:
            for obs in obstacles:
                if obs['type'] == 'sphere':
                    self._draw_sphere(ax, obs['center'], obs['radius'])
                    
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title(title)
        ax.legend()
        ax.grid(True)
        
        plt.tight_layout()
        return fig
        
    def _draw_sphere(self, ax, center, radius, alpha=0.3, color='red'):
        """绘制球形障碍物"""
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        x = radius * np.outer(np.cos(u), np.sin(v)) + center[0]
        y = radius * np.outer(np.sin(u), np.sin(v)) + center[1]
        z = radius * np.outer(np.ones(np.size(u)), np.cos(v)) + center[2]
        
        ax.plot_surface(x, y, z, alpha=alpha, color=color)
        
    def plot_training_curves(self, metrics: Dict[str, List[float]], 
                           save_path: Optional[str] = None):
        """绘制训练曲线"""
        fig, axes = plt.subplots(2, 2, figsize=self.figsize)
        axes = axes.flatten()
        
        for i, (metric_name, values) in enumerate(metrics.items()):
            if i >= 4:
                break
                
            axes[i].plot(values)
# ==================== configs/default.yaml ====================
cat > auv_project/configs/default.yaml << 'EOF'
# AUV系统配置文件
auv:
  mass: 185.0  # kg
  length: 1.8  # m
  radius: 0.15  # m
  buoyancy_center: [0, 0, 0.02]  # m
  center_of_mass: [0, 0, 0]
  inertia_matrix: [[30, 0, 0], [0, 35, 0], [0, 0, 40]]  # kg·m²
  
  # 水动力系数
  added_mass: 
    diagonal: [20, 30, 30, 2, 3, 3]  # 附加质量
  drag_coefficients:
    linear: [25, 40, 40, 15, 20, 20]
    quadratic: [50, 80, 80, 30, 40, 40]
  
  # 推进器配置
  thrusters:
    max_force: [100, 50, 50]  # N
    max_torque: [20, 30, 30]  # N·m

environment:
  bounds: [[-50, 50], [-50, 50], [-30, 0]]  # [x, y, z] 范围
  obstacle_density: 0.15  # 障碍物密度
  current_velocity: [0.2, 0.1, 0]  # 海流速度 m/s
  
perception:
  sensor_range: 10.0  # m
  voxel_size: 0.5  # m
  update_rate: 10  # Hz
  
planner:
  rrt:
    max_iterations: 5000
    step_size: 2.0
    goal_bias: 0.15
    rewire_radius: 5.0
  
  chomp:
    iterations: 100
    learning_rate: 0.1
    obstacle_cost_weight: 100
    smoothness_weight: 10
    velocity_limit: 2.0  # m/s
    angular_velocity_limit: 0.5  # rad/s
    curvature_limit: 0.3  # 1/m
    
safety:
  cbf:
    barrier_distance: 2.0  # m
    alpha: 2.0  # CBF参数
    qp_weight_safety: 1000
    qp_weight_tracking: 1
    
irl:
  actor_lr: 3e-4
  critic_lr: 3e-4
  gamma: 0.99
  tau: 0.005
  batch_size: 256
  buffer_size: 1000000
  hidden_dims: [512, 512, 256]
  training_episodes: 10000
  
visualization:
  enable: true
  update_rate: 30  # Hz
  trajectory_color: [0, 1, 0]
  obstacle_color: [1, 0, 0]
EOF

# ==================== src/simulator/auv_6dof.py ====================
cat > auv_project/src/simulator/auv_6dof.py << 'EOF'
"""
6自由度AUV动力学模型
包含完整的水动力效应、推进器模型和环境扰动
"""
import numpy as np
from scipy.integrate import odeint
from typing import Tuple, Dict, Optional

class AUV6DOF:
    def __init__(self, config: dict):
        """
        初始化6自由度AUV模型
        状态: [x, y, z, φ, θ, ψ, u, v, w, p, q, r]
        位置(x,y,z), 姿态欧拉角(φ,θ,ψ), 线速度(u,v,w), 角速度(p,q,r)
        """
        self.config = config['auv']
        
        # 质量和惯性矩阵
        self.m = self.config['mass']
        self.I = np.array(self.config['inertia_matrix'])
        
        # 附加质量矩阵
        self.Ma = np.diag(self.config['added_mass']['diagonal'])
        
        # 阻力系数
        self.Dl = np.array(self.config['drag_coefficients']['linear'])
        self.Dq = np.array(self.config['drag_coefficients']['quadratic'])
        
        # 浮心和重心
        self.rb = np.array(self.config['buoyancy_center'])
        self.rg = np.array(self.config['center_of_mass'])
        
        # 推进器限制
        self.max_force = np.array(self.config['thrusters']['max_force'])
        self.max_torque = np.array(self.config['thrusters']['max_torque'])
        
        # 重力和浮力
        self.W = self.m * 9.81
        self.B = self.W * 1.02  # 略微正浮力
        
        # 当前状态
        self.state = np.zeros(12)
        self.time = 0.0
        
    def set_state(self, state: np.ndarray):
        """设置AUV状态"""
        self.state = state.copy()
        
    def get_state(self) -> np.ndarray:
        """获取当前状态"""
        return self.state.copy()
        
    def dynamics(self, state: np.ndarray, t: float, tau: np.ndarray, 
                 disturbance: Optional[np.ndarray] = None) -> np.ndarray:
        """
        6自由度动力学方程
        输入:
            state: 12维状态向量
            t: 时间
            tau: 6维控制输入 [Fx, Fy, Fz, Tx, Ty, Tz]
            disturbance: 6维扰动力/力矩
        """
        # 解析状态
        eta = state[:6]  # 位置和姿态
        nu = state[6:]   # 速度
        
        pos = eta[:3]
        angles = eta[3:]
        vel_linear = nu[:3]
        vel_angular = nu[3:]
        
        # 限制控制输入
        tau_limited = np.zeros(6)
        tau_limited[:3] = np.clip(tau[:3], -self.max_force, self.max_force)
        tau_limited[3:] = np.clip(tau[3:], -self.max_torque, self.max_torque)
        
        # 坐标转换矩阵
        J = self._jacobian(angles)
        
        # 质量矩阵（包含附加质量）
        M = self._mass_matrix()
        
        # 科氏力和向心力
        C = self._coriolis_matrix(nu)
        
        # 阻力
        D = self._damping_matrix(nu)
        
        # 重力和浮力
        g = self._gravity_buoyancy(angles)
        
        # 加入环境扰动
        if disturbance is not None:
            tau_total = tau_limited + disturbance
        else:
            tau_total = tau_limited
            
        # 动力学方程: M*nu_dot + C*nu + D*nu + g = tau
        nu_dot = np.linalg.inv(M) @ (tau_total - C @ nu - D @ nu - g)
        
        # 运动学方程
        eta_dot = J @ nu
        
        # 组合状态导数
        state_dot = np.concatenate([eta_dot, nu_dot])
        
        return state_dot
        
    def _jacobian(self, angles: np.ndarray) -> np.ndarray:
        """计算从体坐标系到惯性坐标系的转换矩阵"""
        phi, theta, psi = angles
        
        # 旋转矩阵
        R = self._rotation_matrix(phi, theta, psi)
        
        # 角速度转换矩阵
        T = np.array([
            [1, np.sin(phi)*np.tan(theta), np.cos(phi)*np.tan(theta)],
            [0, np.cos(phi), -np.sin(phi)],
            [0, np.sin(phi)/np.cos(theta), np.cos(phi)/np.cos(theta)]
        ])
        
        # 组合雅可比矩阵
        J = np.zeros((6, 6))
        J[:3, :3] = R
        J[3:, 3:] = T
        
        return J
        
    def _rotation_matrix(self, phi: float, theta: float, psi: float) -> np.ndarray:
        """计算旋转矩阵"""
        R = np.array([
            [np.cos(psi)*np.cos(theta), 
             np.cos(psi)*np.sin(theta)*np.sin(phi) - np.sin(psi)*np.cos(phi),
             np.cos(psi)*np.sin(theta)*np.cos(phi) + np.sin(psi)*np.sin(phi)],
            [np.sin(psi)*np.cos(theta),
             np.sin(psi)*np.sin(theta)*np.sin(phi) + np.cos(psi)*np.cos(phi),
             np.sin(psi)*np.sin(theta)*np.cos(phi) - np.cos(psi)*np.sin(phi)],
            [-np.sin(theta),
             np.cos(theta)*np.sin(phi),
             np.cos(theta)*np.cos(phi)]
        ])
        return R
        
    def _mass_matrix(self) -> np.ndarray:
        """构建质量矩阵（含附加质量）"""
        M = np.zeros((6, 6))
        M[:3, :3] = np.eye(3) * self.m + np.diag(self.Ma[:3])
        M[3:, 3:] = self.I + np.diag(self.Ma[3:])
        return M
        
    def _coriolis_matrix(self, nu: np.ndarray) -> np.ndarray:
        """计算科氏力矩阵"""
        v = nu[:3]
        w = nu[3:]
        
        C = np.zeros((6, 6))
        
        # 刚体科氏力
        C[:3, 3:] = -self.m * self._skew(v)
        C[3:, :3] = -self.m * self._skew(v)
        C[3:, 3:] = -self._skew(self.I @ w)
        
        # 附加质量科氏力
        C[:3, 3:] -= np.diag(self.Ma[:3]) @ self._skew(v)
        C[3:, :3] -= np.diag(self.Ma[:3]) @ self._skew(v)
        C[3:, 3:] -= np.diag(self.Ma[3:]) @ self._skew(w)
        
        return C
        
    def _damping_matrix(self, nu: np.ndarray) -> np.ndarray:
        """计算阻尼矩阵"""
        D = np.zeros((6, 6))
        
        # 线性阻尼
        D += np.diag(self.Dl)
        
        # 二次阻尼
        for i in range(6):
            D[i, i] += self.Dq[i] * np.abs(nu[i])
            
        return D
        
    def _gravity_buoyancy(self, angles: np.ndarray) -> np.ndarray:
        """计算重力和浮力"""
        phi, theta, psi = angles
        
        g = np.zeros(6)
        
        # 重力分量
        g[2] = self.W * np.cos(theta) * np.cos(phi)
        g[3] = self.W * (self.rg[1] * np.cos(theta) * np.cos(phi) - 
                         self.rg[2] * np.cos(theta) * np.sin(phi))
        g[4] = self.W * (-self.rg[2] * np.sin(theta) - 
                         self.rg[0] * np.cos(theta) * np.cos(phi))
        
        # 浮力分量
        g[2] -= self.B * np.cos(theta) * np.cos(phi)
        g[3] -= self.B * (self.rb[1] * np.cos(theta) * np.cos(phi) - 
                          self.rb[2] * np.cos(theta) * np.sin(phi))
        g[4] -= self.B * (-self.rb[2] * np.sin(theta) - 
                          self.rb[0] * np.cos(theta) * np.cos(phi))
        
        return g
        
    def _skew(self, v: np.ndarray) -> np.ndarray:
        """生成反对称矩阵"""
        return np.array([
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0]
        ])
        
    def step(self, tau: np.ndarray, dt: float, 
             disturbance: Optional[np.ndarray] = None) -> np.ndarray:
        """
        执行一步仿真
        """
        # 使用ODE求解器
        sol = odeint(self.dynamics, self.state, [0, dt], 
                     args=(tau, disturbance))
        
        self.state = sol[-1]
        self.time += dt
        
        return self.state.copy()
        
    def get_position(self) -> np.ndarray:
        """获取位置"""
        return self.state[:3].copy()
        
    def get_orientation(self) -> np.ndarray:
        """获取姿态角"""
        return self.state[3:6].copy()
        
    def get_velocity(self) -> np.ndarray:
        """获取速度"""
        return self.state[6:].copy()
EOF

# ==================== src/simulator/environment.py ====================
cat > auv_project/src/simulator/environment.py << 'EOF'
"""
水下环境模拟器
包含障碍物生成、海流模拟和传感器感知
"""
import numpy as np
from typing import List, Tuple, Optional, Dict
import open3d as o3d

class UnderwaterEnvironment:
    def __init__(self, config: dict):
        """
        初始化水下环境
        """
        self.config = config['environment']
        self.bounds = np.array(self.config['bounds'])
        self.obstacle_density = self.config['obstacle_density']
        self.current_velocity = np.array(self.config['current_velocity'])
        
        # 障碍物列表
        self.obstacles = []
        self.obstacle_tree = None  # KD-tree for fast collision checking
        
        # 生成环境
        self._generate_environment()
        
    def _generate_environment(self):
        """生成复杂的水下环境（狭缝、岩石、洞穴）"""
        self.obstacles = []
        
        # 生成大型岩石障碍物
        n_rocks = int(self.obstacle_density * 100)
        for _ in range(n_rocks):
            center = np.random.uniform(self.bounds[:, 0], self.bounds[:, 1])
            radius = np.random.uniform(2, 8)  # 大型障碍物
            self.obstacles.append({
                'type': 'sphere',
                'center': center,
                'radius': radius
            })
            
        # 生成狭缝墙体
        n_walls = 5
        for i in range(n_walls):
            # 墙体位置
            x_pos = self.bounds[0, 0] + (i + 1) * (self.bounds[0, 1] - self.bounds[0, 0]) / (n_walls + 1)
            
            # 狭缝参数
            gap_center = np.random.uniform(self.bounds[1, 0] + 10, self.bounds[1, 1] - 10)
            gap_width = np.random.uniform(5, 10)  # 狭缝宽度
            
            # 上墙
            self.obstacles.append({
                'type': 'box',
                'center': [x_pos, (self.bounds[1, 1] + gap_center + gap_width/2) / 2, self.bounds[2, 0] / 2],
                'size': [2, self.bounds[1, 1] - gap_center - gap_width/2, -self.bounds[2, 0]]
            })
            
            # 下墙
            self.obstacles.append({
                'type': 'box',
                'center': [x_pos, (self.bounds[1, 0] + gap_center - gap_width/2) / 2, self.bounds[2, 0] / 2],
                'size': [2, gap_center - gap_width/2 - self.bounds[1, 0], -self.bounds[2, 0]]
            })
            
        # 生成海底地形
        self._generate_terrain()
        
        # 构建KD树加速碰撞检测
        self._build_kdtree()
        
    def _generate_terrain(self):
        """生成海底地形"""
        # 使用正弦函数生成起伏地形
        x_range = np.linspace(self.bounds[0, 0], self.bounds[0, 1], 20)
        y_range = np.linspace(self.bounds[1, 0], self.bounds[1, 1], 20)
        
        for x in x_range:
            for y in y_range:
                # 地形高度
                z = self.bounds[2, 0] + 2 * np.sin(x/10) * np.cos(y/10)
                if np.random.random() < 0.3:  # 30%概率生成地形凸起
                    self.obstacles.append({
                        'type': 'sphere',
                        'center': [x, y, z],
                        'radius': np.random.uniform(1, 3)
                    })
                    
    def _build_kdtree(self):
        """构建KD树用于快速碰撞检测"""
        points = []
        for obs in self.obstacles:
            if obs['type'] == 'sphere':
                # 为球体生成表面点
                n_points = 50
                for _ in range(n_points):
                    theta = np.random.uniform(0, 2*np.pi)
                    phi = np.random.uniform(0, np.pi)
                    r = obs['radius']
                    x = obs['center'][0] + r * np.sin(phi) * np.cos(theta)
                    y = obs['center'][1] + r * np.sin(phi) * np.sin(theta)
                    z = obs['center'][2] + r * np.cos(phi)
                    points.append([x, y, z])
            elif obs['type'] == 'box':
                # 为箱体生成角点
                c = obs['center']
                s = obs['size']
                for dx in [-s[0]/2, s[0]/2]:
                    for dy in [-s[1]/2, s[1]/2]:
                        for dz in [-s[2]/2, s[2]/2]:
                            points.append([c[0]+dx, c[1]+dy, c[2]+dz])
                            
        if points:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(np.array(points))
            self.obstacle_tree = o3d.geometry.KDTreeFlann(pcd)
            
    def check_collision(self, position: np.ndarray, radius: float = 0.5) -> bool:
        """
        检查给定位置是否与障碍物碰撞
        """
        for obs in self.obstacles:
            if obs['type'] == 'sphere':
                dist = np.linalg.norm(position - obs['center'])
                if dist < obs['radius'] + radius:
                    return True
            elif obs['type'] == 'box':
                # 简化的箱体碰撞检测
                c = obs['center']
                s = obs['size']
                if (abs(position[0] - c[0]) < abs(s[0]/2) + radius and
                    abs(position[1] - c[1]) < abs(s[1]/2) + radius and
                    abs(position[2] - c[2]) < abs(s[2]/2) + radius):
                    return True
        return False
        
    def get_local_obstacles(self, position: np.ndarray, radius: float) -> List[Dict]:
        """
        获取局部范围内的障碍物
        """
        local_obstacles = []
        for obs in self.obstacles:
            if obs['type'] == 'sphere':
                dist = np.linalg.norm(position - obs['center'])
                if dist < radius + obs['radius']:
                    local_obstacles.append(obs)
            elif obs['type'] == 'box':
                # 简化判断
                c = obs['center']
                if np.linalg.norm(position - c) < radius + np.linalg.norm(obs['size'])/2:
                    local_obstacles.append(obs)
        return local_obstacles
        
    def get_current(self, position: np.ndarray, time: float) -> np.ndarray:
        """
        获取给定位置的海流速度
        包含空间和时间变化
        """
        # 基础海流
        current = self.current_velocity.copy()
        
        # 添加涡流效应
        vortex_center = [0, 0, -15]
        r = position[:2] - vortex_center[:2]
        r_mag = np.linalg.norm(r)
        if r_mag > 0.1:
            vortex_strength = 0.5 * np.exp(-r_mag/10)
            current[0] += -vortex_strength * r[1] / r_mag
            current[1] += vortex_strength * r[0] / r_mag
            
        # 时变扰动
        current += 0.1 * np.sin(0.5 * time) * np.array([1, 0.5, 0])
        
        return current
        
    def get_disturbance_force(self, position: np.ndarray, velocity: np.ndarray, 
                             time: float) -> np.ndarray:
        """
        计算环境扰动力（海流阻力）
        """
        current = self.get_current(position, time)
        relative_vel = velocity[:3] - current
        
        # 简化的流体阻力模型
        drag_coeff = 0.5
        force = -drag_coeff * relative_vel * np.linalg.norm(relative_vel)
        
        # 扩展到6维（力和力矩）
        disturbance = np.zeros(6)
        disturbance[:3] = force
        
        return disturbance
        
    def is_goal_reached(self, position: np.ndarray, goal: np.ndarray, 
                       tolerance: float = 1.0) -> bool:
        """判断是否到达目标"""
        return np.linalg.norm(position - goal) < tolerance
        
    def is_in_bounds(self, position: np.ndarray) -> bool:
        """判断位置是否在环境边界内"""
        return np.all(position >= self.bounds[:, 0]) and np.all(position <= self.bounds[:, 1])
        
    def visualize(self):
        """可视化环境"""
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
        
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # 绘制障碍物
        for obs in self.obstacles:
            if obs['type'] == 'sphere':
                u = np.linspace(0, 2 * np.pi, 20)
                v = np.linspace(0, np.pi, 20)
                x = obs['radius'] * np.outer(np.cos(u), np.sin(v)) + obs['center'][0]
                y = obs['radius'] * np.outer(np.sin(u), np.sin(v)) + obs['center'][1]
                z = obs['radius'] * np.outer(np.ones(np.size(u)), np.cos(v)) + obs['center'][2]
                ax.plot_surface(x, y, z, alpha=0.5, color='red')
                
        ax.set_xlim(self.bounds[0])
        ax.set_ylim(self.bounds[1])
        ax.set_zlim(self.bounds[2])
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('Underwater Environment')
        
        plt.show()
EOF

# ==================== src/perception/local_map.py ====================
cat > auv_project/src/perception/local_map.py << 'EOF'
"""
局部地图构建和管理
基于声呐/相机数据的局部占据网格图
"""
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import deque

class LocalMap:
    def __init__(self, config: dict):
        """
        初始化局部地图
        """
        self.config = config['perception']
        self.sensor_range = self.config['sensor_range']
        self.voxel_size = self.config['voxel_size']
        self.update_rate = self.config['update_rate']
        
        # 局部地图参数
        self.map_size = int(2 * self.sensor_range / self.voxel_size)
        self.map_center = np.zeros(3)
        
        # 占据网格 (0: 未知, 0.5: 空闲, 1: 占据)
        self.occupancy_grid = 0.5 * np.ones((self.map_size, self.map_size, self.map_size))
        
        # 历史地图缓存
        self.map_history = deque(maxlen=10)
        
    def update(self, auv_position: np.ndarray, auv_orientation: np.ndarray,
               obstacles: List[Dict], sensor_data: Optional[np.ndarray] = None):
        """
        更新局部地图
        输入:
            auv_position: AUV当前位置
            auv_orientation: AUV当前姿态
            obstacles: 检测到的障碍物列表
            sensor_data: 原始传感器数据（可选）
        """
        # 更新地图中心
        self.map_center = auv_position.copy()
        
        # 重置占据网格
        self.occupancy_grid = 0.5 * np.ones((self.map_size, self.map_size, self.map_size))
        
        # 模拟声呐扫描
        self._sonar_scan(auv_position, auv_orientation, obstacles)
        
        # 如果有真实传感器数据，融合进来
        if sensor_data is not None:
            self._fuse_sensor_data(sensor_data, auv_position)
            
        # 保存历史
        self.map_history.append(self.occupancy_grid.copy())
        
    def _sonar_scan(self, position: np.ndarray, orientation: np.ndarray, 
                   obstacles: List[Dict]):
        """
        模拟前视声呐扫描
        """
        # 声呐参数
        fov_horizontal = np.pi / 3  # 60度水平视角
        fov_vertical = np.pi / 6    # 30度垂直视角
        n_beams = 30
        
        # 生成声呐波束方向
        for i in range(n_beams):
            for j in range(n_beams):
                # 波束角度
                h_angle = -fov_horizontal/2 + i * fov_horizontal/n_beams
                v_angle = -fov_vertical/2 + j * fov_vertical/n_beams
                
                # 考虑AUV姿态
                yaw = orientation[2]
                pitch = orientation[1]
                
                # 波束方向（世界坐标系）
                beam_dir = np.array([
                    np.cos(yaw + h_angle) * np.cos(pitch + v_angle),
                    np.sin(yaw + h_angle) * np.cos(pitch + v_angle),
                    np.sin(pitch + v_angle)
                ])
                
                # 射线追踪
                hit_point = self._ray_cast(position, beam_dir, obstacles)
                if hit_point is not None:
                    self._update_grid_ray(position, hit_point)
                    
    def _ray_cast(self, origin: np.ndarray, direction: np.ndarray, 
                  obstacles: List[Dict]) -> Optional[np.ndarray]:
        """
        射线与障碍物相交检测
        """
        min_dist = self.sensor_range
        hit_point = None
        
        for obs in obstacles:
            if obs['type'] == 'sphere':
                # 射线与球体相交
                oc = origin - obs['center']
                a = np.dot(direction, direction)
                b = 2.0 * np.dot(oc, direction)
                c = np.dot(oc, oc) - obs['radius']**2
                discriminant = b*b - 4*a*c
                
                if discriminant > 0:
                    t = (-b - np.sqrt(discriminant)) / (2*a)
                    if 0 < t < min_dist:
                        min_dist = t
                        hit_point = origin + t * direction
                        
            elif obs['type'] == 'box':
                # 简化的箱体相交检测
                center = np.array(obs['center'])
                size = np.array(obs['size'])
                
                # AABB相交测试
                t_min = (center - size/2 - origin) / (direction + 1e-10)
                t_max = (center + size/2 - origin) / (direction + 1e-10)
                
                t_enter = np.max(np.minimum(t_min, t_max))
                t_exit = np.min(np.maximum(t_min, t_max))
                
                if t_enter < t_exit and t_enter > 0 and t_enter < min_dist:
                    min_dist = t_enter
                    hit_point = origin + t_enter * direction
                    
        return hit_point
        
    def _update_grid_ray(self, start: np.ndarray, end: np.ndarray):
        """
        更新占据网格（基于射线）
        """
        # 计算射线经过的体素
        ray_length = np.linalg.norm(end - start)
        n_steps = int(ray_length / self.voxel_size) + 1
        
        for i in range(n_steps):
            t = i / n_steps
            point = start + t * (end - start)
            
            # 转换到网格坐标
            grid_pos = self._world_to_grid(point)
            
            if self._is_valid_grid_pos(grid_pos):
                if i < n_steps - 1:
                    # 空闲空间
                    self.occupancy_grid[grid_pos[0], grid_pos[1], grid_pos[2]] = \
                        max(0, self.occupancy_grid[grid_pos[0], grid_pos[1], grid_pos[2]] - 0.1)
                else:
                    # 障碍物
                    self.occupancy_grid[grid_pos[0], grid_pos[1], grid_pos[2]] = 1.0
                    
    def _world_to_grid(self, world_pos: np.ndarray) -> np.ndarray:
        """世界坐标转网格坐标"""
        relative_pos = world_pos - self.map_center + self.sensor_range
        grid_pos = (relative_pos / self.voxel_size).astype(int)
        return grid_pos
        
    def _grid_to_world(self, grid_pos: np.ndarray) -> np.ndarray:
        """网格坐标转世界坐标"""
        world_pos = grid_pos * self.voxel_size - self.sensor_range + self.map_center
        return world_pos
        
    def _is_valid_grid_pos(self, grid_pos: np.ndarray) -> bool:
        """检查网格坐标是否有效"""
        return np.all(grid_pos >= 0) and np.all(grid_pos < self.map_size)
        
    def _fuse_sensor_data(self, sensor_data: np.ndarray, position: np.ndarray):
        """
        融合真实传感器数据（如点云）
        """
        # 这里可以加入真实传感器数据的处理
        pass
        
    def get_occupancy_probability(self, world_pos: np.ndarray) -> float:
        """
        获取指定位置的占据概率
        """
        grid_pos = self._world_to_grid(world_pos)
        if self._is_valid_grid_pos(grid_pos):
            return self.occupancy_grid[grid_pos[0], grid_pos[1], grid_pos[2]]
        return 0.5  # 未知区域
        
    def get_free_space(self) -> List[np.ndarray]:
        """
        获取空闲空间点
        """
        free_indices = np.where(self.occupancy_grid < 0.3)
        free_points = []
        for i in range(len(free_indices[0])):
            grid_pos = np.array([free_indices[0][i], free_indices[1][i], free_indices[2][i]])
            world_pos = self._grid_to_world(grid_pos)
            free_points.append(world_pos)
        return free_points
        
    def get_obstacles(self) -> List[np.ndarray]:
        """
        获取障碍物点
        """
        obstacle_indices = np.where(self.occupancy_grid > 0.7)
        obstacle_points = []
        for i in range(len(obstacle_indices[0])):
            grid_pos = np.array([obstacle_indices[0][i], obstacle_indices[1][i], obstacle_indices[2][i]])
            world_pos = self._grid_to_world(grid_pos)
            obstacle_points.append(world_pos)
        return obstacle_points
        
    def get_exploration_frontier(self) -> List[np.ndarray]:
        """
        获取探索边界（未知区域边缘）
        """
        frontier_points = []
        unknown_mask = np.abs(self.occupancy_grid - 0.5) < 0.1
        free_mask = self.occupancy_grid < 0.3
        
        # 寻找未知区域与已知空闲区域的边界
        for i in range(1, self.map_size-1):
            for j in range(1, self.map_size-1):
                for k in range(1, self.map_size-1):
                    if unknown_mask[i, j, k]:
                        # 检查邻域是否有空闲空间
                        neighbors = self.occupancy_grid[i-1:i+2, j-1:j+2, k-1:k+2]
                        if np.any(neighbors < 0.3):
                            grid_pos = np.array([i, j, k])
                            world_pos = self._grid_to_world(grid_pos)
                            frontier_points.append(world_pos)
                            
        return frontier_points
EOF

# ==================== src/planners/global_rrt_star.py ====================
cat > auv_project/src/planners/global_rrt_star.py << 'EOF'
"""
RRT*全局路径规划器
用于生成初始可行路径
"""
import numpy as np
from typing import List, Tuple, Optional, Callable
import heapq

class RRTStar:
    def __init__(self, config: dict):
        """
        初始化RRT*规划器
        """
        self.config = config['planner']['rrt']
        self.max_iterations = self.config['max_iterations']
        self.step_size = self.config['step_size']
        self.goal_bias = self.config['goal_bias']
        self.rewire_radius = self.config['rewire_radius']
        
        # 树结构
        self.nodes = []
        self.edges = {}
        self.costs = {}
        
    class Node:
        def __init__(self, position: np.ndarray, parent: Optional[int] = None):
            self.position = position
            self.parent = parent
            
    def plan(self, start: np.ndarray, goal: np.ndarray, 
             collision_check: Callable, bounds: np.ndarray) -> Optional[List[np.ndarray]]:
        """
        执行RRT*路径规划
        输入:
            start: 起始位置
            goal: 目标位置
            collision_check: 碰撞检测函数
            bounds: 环境边界
        返回:
            路径点列表（如果找到）
        """
        # 初始化
        self.nodes = [self.Node(start)]
        self.edges = {0: []}
        self.costs = {0: 0}
        
        goal_node_id = None
        
        for iteration in range(self.max_iterations):
            # 采样随机点（带目标偏置）
            if np.random.random() < self.goal_bias:
                random_point = goal
            else:
                random_point = self._sample_free(bounds)
                
            # 找最近节点
            nearest_id = self._nearest_neighbor(random_point)
            nearest_node = self.nodes[nearest_id]
            
            # 扩展
            new_point = self._steer(nearest_node.position, random_point)
            
            # 碰撞检测
            if collision_check(new_point) or not self._is_path_free(nearest_node.position, new_point, collision_check):
                continue
                
            # 添加新节点
            new_node = self.Node(new_point, nearest_id)
            new_id = len(self.nodes)
            self.nodes.append(new_node)
            
            # 寻找附近节点进行重连
            near_ids = self._find_near_nodes(new_point)
            
            # 选择最佳父节点
            min_cost = self.costs[nearest_id] + np.linalg.norm(new_point - nearest_node.position)
            best_parent = nearest_id
            
            for near_id in near_ids:
                near_node = self.nodes[near_id]
                if self._is_path_free(near_node.position, new_point, collision_check):
                    cost = self.costs[near_id] + np.linalg.norm(new_point - near_node.position)
                    if cost < min_cost:
                        min_cost = cost
                        best_parent = near_id
                        
            # 更新父节点
            new_node.parent = best_parent
            self.costs[new_id] = min_cost
            
            # 添加边
            if best_parent not in self.edges:
                self.edges[best_parent] = []
            self.edges[best_parent].append(new_id)
            
            # 重新布线
            self._rewire(new_id, near_ids, collision_check)
            
            # 检查是否到达目标
            if np.linalg.norm(new_point - goal) < self.step_size:
                goal_node_id = new_id
                # 继续优化一段时间
                if iteration > self.max_iterations * 0.5:
                    break
                    
        # 提取路径
        if goal_node_id is not None:
            path = self._extract_path(goal_node_id)
            return self._smooth_path(path, collision_check)
        
        return None
        
    def _sample_free(self, bounds: np.ndarray) -> np.ndarray:
        """在边界内随机采样"""
        return np.random.uniform(bounds[:, 0], bounds[:, 1])
        
    def _nearest_neighbor(self, point: np.ndarray) -> int:
        """找最近节点"""
        min_dist = float('inf')
        nearest_id = 0
        
        for i, node in enumerate(self.nodes):
            dist = np.linalg.norm(node.position - point)
            if dist < min_dist:
                min_dist = dist
                nearest_id = i
                
        return nearest_id
        
    def _steer(self, from_point: np.ndarray, to_point: np.ndarray) -> np.ndarray:
        """按步长扩展"""
        direction = to_point - from_point
        distance = np.linalg.norm(direction)
        
        if distance < self.step_size:
            return to_point
        else:
            return from_point + (direction / distance) * self.step_size
            
    def _is_path_free(self, from_point: np.ndarray, to_point: np.ndarray, 
                      collision_check: Callable) -> bool:
        """检查路径是否无碰撞"""
        # 离散化路径
        distance = np.linalg.norm(to_point - from_point)
        n_checks = int(distance / 0.5) + 1
        
        for i in range(n_checks + 1):
            t = i / n_checks
            point = from_point + t * (to_point - from_point)
            if collision_check(point):
                return False
                
        return True
        
    def _find_near_nodes(self, point: np.ndarray) -> List[int]:
        """查找附近节点"""
        near_ids = []
        for i, node in enumerate(self.nodes):
            if np.linalg.norm(node.position - point) < self.rewire_radius:
                near_ids.append(i)
        return near_ids
        
    def _rewire(self, new_id: int, near_ids: List[int], collision_check: Callable):
        """重新布线以优化树"""
        new_node = self.nodes[new_id]
        
        for near_id in near_ids:
            near_node = self.nodes[near_id]
            
            # 计算通过新节点的成本
            new_cost = self.costs[new_id] + np.linalg.norm(near_node.position - new_node.position)
            
            # 如果更优且无碰撞
            if new_cost < self.costs.get(near_id, float('inf')):
                if self._is_path_free(new_node.position, near_node.position, collision_check):
                    # 更新父节点
                    old_parent = near_node.parent
                    near_node.parent = new_id
                    self.costs[near_id] = new_cost
                    
                    # 更新边
                    if old_parent is not None and old_parent in self.edges:
                        if near_id in self.edges[old_parent]:
                            self.edges[old_parent].remove(near_id)
                    
                    if new_id not in self.edges:
                        self.edges[new_id] = []
                    self.edges[new_id].append(near_id)
                    
    def _extract_path(self, goal_id: int) -> List[np.ndarray]:
        """提取路径"""
        path = []
        current_id = goal_id
        
        while current_id is not None:
            path.append(self.nodes[current_id].position)
            current_id = self.nodes[current_id].parent
            
        return list(reversed(path))
        
    def _smooth_path(self, path: List[np.ndarray], collision_check: Callable) -> List[np.ndarray]:
        """路径平滑（简单的捷径优化）"""
        if len(path) < 3:
            return path
            
        smoothed = [path[0]]
        i = 0
        
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1:
                if self._is_path_free(path[i], path[j], collision_check):
                    smoothed.append(path[j])
                    i = j
                    break
                j -= 1
            else:
                i += 1
                if i < len(path):
                    smoothed.append(path[i])
                    
        return smoothed
EOF

# ==================== src/planners/constrained_chomp.py ====================
cat > auv_project/src/planners/constrained_chomp.py << 'EOF'
"""
带硬约束的二阶CHOMP轨迹优化器
Covariant Hamiltonian Optimization for Motion Planning with constraints
"""
import numpy as np
from scipy.interpolate import BSpline
from typing import List, Tuple, Optional, Callable
import cvxpy as cp

class ConstrainedCHOMP:
    def __init__(self, config: dict):
        """
        初始化CHOMP优化器
        """
        self.config = config['planner']['chomp']
        self.iterations = self.config['iterations']
        self.learning_rate = self.config['learning_rate']
        self.obstacle_cost_weight = self.config['obstacle_cost_weight']
        self.smoothness_weight = self.config['smoothness_weight']
        
        # 动力学约束
        self.v_max = self.config['velocity_limit']
        self.omega_max = self.config['angular_velocity_limit']
        self.kappa_max = self.config['curvature_limit']
        
        # 优化变量
        self.trajectory = None
        self.n_points = 0
        self.dt = 0.1
        
    def optimize(self, initial_path: List[np.ndarray], 
                collision_check: Callable,
                local_map: Optional[object] = None) -> np.ndarray:
        """
        优化轨迹
        输入:
            initial_path: 初始路径点
            collision_check: 碰撞检测函数
            local_map: 局部地图（用于梯度计算）
        返回:
            优化后的轨迹 [N, 3]
        """
        # 初始化轨迹
        self.n_points = len(initial_path) * 3  # 增加密度
        self.trajectory = self._interpolate_path(initial_path, self.n_points)
        
        # 二阶牛顿优化
        for iter in range(self.iterations):
            # 计算梯度和Hessian
            gradient = self._compute_gradient(collision_check, local_map)
            hessian = self._compute_hessian()
            
            # 牛顿步
            try:
                delta = -np.linalg.solve(hessian + 1e-4 * np.eye(hessian.shape[0]), gradient.flatten())
                delta = delta.reshape(self.trajectory.shape)
            except:
                # 如果Hessian不可逆，使用梯度下降
                delta = -self.learning_rate * gradient
                
            # 应用硬约束投影
            self.trajectory = self._project_constraints(self.trajectory + delta)
            
            # 检查收敛
            if np.linalg.norm(delta) < 1e-3:
                break
                
        return self.trajectory
        
    def _interpolate_path(self, path: List[np.ndarray], n_points: int) -> np.ndarray:
        """使用B样条插值路径"""
        path_array = np.array(path)
        
        # 参数化
        t = np.linspace(0, 1, len(path))
        t_new = np.linspace(0, 1, n_points)
        
        # 3次B样条插值
        trajectory = np.zeros((n_points, 3))
        for dim in range(3):
            # 使用scipy的BSpline
            k = min(3, len(path) - 1)  # 样条阶数
            tck = np.zeros(len(path) + k + 1)
            tck[:k] = 0
            tck[-k:] = 1
            tck[k:-k] = np.linspace(0, 1, len(path) - k + 1)
            
            # 创建B样条
            spl = BSpline(tck, path_array[:, dim], k)
            trajectory[:, dim] = spl(t_new)
            
        return trajectory
        
    def _compute_gradient(self, collision_check: Callable, 
                         local_map: Optional[object]) -> np.ndarray:
        """计算成本函数梯度"""
        gradient = np.zeros_like(self.trajectory)
        
        # 障碍物成本梯度
        for i in range(len(self.trajectory)):
            point = self.trajectory[i]
            
            # 计算到最近障碍物的梯度
            if local_map is not None:
                # 使用局部地图的占据概率梯度
                obs_gradient = self._obstacle_gradient_from_map(point, local_map)
            else:
                # 使用简单的碰撞检测
                obs_gradient = self._obstacle_gradient_simple(point, collision_check)
                
            gradient[i] += self.obstacle_cost_weight * obs_gradient
            
        # 平滑成本梯度（加速度最小化）
        smooth_gradient = self._smoothness_gradient()
        gradient += self.smoothness_weight * smooth_gradient
        
        return gradient
        
    def _compute_hessian(self) -> np.ndarray:
        """计算Hessian矩阵（仅平滑项，障碍物项近似为对角）"""
        n = len(self.trajectory)
        H = np.zeros((3*n, 3*n))
        
        # 平滑项的Hessian（三对角）
        for i in range(1, n-1):
            for d in range(3):
                idx = 3*i + d
                H[idx, idx] += 4 * self.smoothness_weight
                if i > 0:
                    H[idx, idx-3] -= 2 * self.smoothness_weight
                    H[idx-3, idx] -= 2 * self.smoothness_weight
                if i < n-1:
                    H[idx, idx+3] -= 2 * self.smoothness_weight
                    H[idx+3, idx] -= 2 * self.smoothness_weight
                    
        # 障碍物项的对角近似
        for i in range(n):
            for d in range(3):
                idx = 3*i + d
                H[idx, idx] += self.obstacle_cost_weight * 0.1
                
        return H
        
    def _obstacle_gradient_from_map(self, point: np.ndarray, 
                                   local_map: object) -> np.ndarray:
        """从局部地图计算障碍物梯度"""
        # 数值梯度
        eps = 0.1
        gradient = np.zeros(3)
        
        for i in range(3):
            point_plus = point.copy()
            point_minus = point.copy()
            point_plus[i] += eps
            point_minus[i] -= eps
            
            cost_plus = local_map.get_occupancy_probability(point_plus)
            cost_minus = local_map.get_occupancy_probability(point_minus)
            
            gradient[i] = (cost_plus - cost_minus) / (2 * eps)
            
        return gradient
        
    def _obstacle_gradient_simple(self, point: np.ndarray, 
                                 collision_check: Callable) -> np.ndarray:
        """简单碰撞梯度（推离障碍物）"""
        if collision_check(point):
            # 随机扰动方向
            return np.random.randn(3)
        return np.zeros(3)
        
    def _smoothness_gradient(self) -> np.ndarray:
        """平滑度梯度（最小化加速度）"""
        n = len(self.trajectory)
        gradient = np.zeros_like(self.trajectory)
        
        # 二阶差分（加速度）
        for i in range(1, n-1):
            gradient[i] = 2 * (2*self.trajectory[i] - self.trajectory[i-1] - self.trajectory[i+1])
            
        return gradient
        
    def _project_constraints(self, trajectory: np.ndarray) -> np.ndarray:
        """
        投影到硬约束空间
        使用二次规划求解最近可行点
        """
        n = len(trajectory)
        constrained_traj = trajectory.copy()
        
        for i in range(1, n-1):
            # 局部轨迹段
            p_prev = constrained_traj[i-1]
            p_curr = trajectory[i]  # 待优化点
            p_next = constrained_traj[i+1] if i+1 < n else trajectory[i+1]
            
            # QP问题：最小化与原轨迹距离
            x = cp.Variable(3)
            objective = cp.Minimize(cp.sum_squares(x - p_curr))
            
            constraints = []
            
            # 速度约束
            v1 = x - p_prev
            v2 = p_next - x
            constraints.append(cp.norm(v1) <= self.v_max * self.dt)
            constraints.append(cp.norm(v2) <= self.v_max * self.dt)
            
            # 曲率约束（近似）
            if i > 0 and i < n-1:
                # 使用三点估计曲率
                acc = p_next - 2*x + p_prev
                constraints.append(cp.norm(acc) <= self.kappa_max * self.dt**2)
                
            # 求解
            prob = cp.Problem(objective, constraints)
            try:
                prob.solve(solver=cp.OSQP, verbose=False)
                if x.value is not None:
                    constrained_traj[i] = x.value
            except:
                # 如果求解失败，保持原值
                constrained_traj[i] = p_curr
                
        return constrained_traj
        
    def get_velocity_profile(self, trajectory: np.ndarray) -> np.ndarray:
        """计算速度剖面"""
        n = len(trajectory)
        velocities = np.zeros(n)
        
        for i in range(1, n):
            velocities[i] = np.linalg.norm(trajectory[i] - trajectory[i-1]) / self.dt
            
        return velocities
        
    def get_curvature_profile(self, trajectory: np.ndarray) -> np.ndarray:
        """计算曲率剖面"""
        n = len(trajectory)
        curvatures = np.zeros(n-2)
        
        for i in range(1, n-1):
            # 三点圆曲率估计
            v1 = trajectory[i] - trajectory[i-1]
            v2 = trajectory[i+1] - trajectory[i]
            
            # 叉积计算曲率
            cross = np.cross(v1, v2)
            denom = np.linalg.norm(v1) * np.linalg.norm(v2)
            
            if denom > 1e-6:
                curvatures[i-1] = np.linalg.norm(cross) / denom
                
        return curvatures
EOF

# ==================== src/planners/local_mppi.py ====================
cat > auv_project/src/planners/local_mppi.py << 'EOF'
"""
局部MPPI (Model Predictive Path Integral) 规划器
用于基于有限感知的实时局部规划
"""
import numpy as np
from typing import Callable, Optional, Tuple

class LocalMPPI:
    def __init__(self, config: dict):
        """
        初始化MPPI局部规划器
        """
        self.horizon = 20  # 预测时域
        self.dt = 0.1
        self.num_samples = 100  # 采样轨迹数
        self.temperature = 0.1  # 温度参数
        
        # 控制限制
        self.u_min = np.array([-50, -25, -25, -10, -15, -15])
        self.u_max = np.array([50, 25, 25, 10, 15, 15])
        
        # 成本权重
        self.Q_pos = np.diag([10, 10, 10])  # 位置误差权重
        self.Q_vel = np.diag([1, 1, 1])     # 速度权重
        self.R = np.diag([0.01, 0.01, 0.01, 0.1, 0.1, 0.1])  # 控制权重
        
        # 控制序列
        self.U = np.zeros((self.horizon, 6))
        
    def plan(self, current_state: np.ndarray, goal: np.ndarray,
             dynamics_model, local_map: object) -> np.ndarray:
        """
        执行
        """
        # 重置采样
        samples_u = self._sample_controls()
        
        # 前向传播所有采样轨迹
        costs = np.zeros(self.num_samples)
        trajectories = []
        
        for k in range(self.num_samples):
            traj, cost = self._forward_simulate(
                current_state, samples_u[k], goal, dynamics_model, local_map
            )
            trajectories.append(traj)
            costs[k] = cost
            
        # 计算权重
        weights = self._compute_weights(costs)
        
        # 加权平均更新控制序列
        self.U = np.sum(weights[:, None, None] * samples_u, axis=0)
        
        return self.U[0]  # 返回第一步控制
        
    def _sample_controls(self) -> np.ndarray:
        """生成控制采样"""
        # 基于当前控制序列的噪声采样
        samples = np.zeros((self.num_samples, self.horizon, 6))
        
        for k in range(self.num_samples):
            for t in range(self.horizon):
                # 高斯噪声
                noise = np.random.multivariate_normal(np.zeros(6), 
                                                    np.diag([100, 25, 25, 4, 9, 9]))
                samples[k, t] = np.clip(self.U[t] + noise, self.u_min, self.u_max)
                
        return samples
        
    def _forward_simulate(self, initial_state: np.ndarray, controls: np.ndarray,
                         goal: np.ndarray, dynamics_model, local_map) -> Tuple[np.ndarray, float]:
        """前向仿真轨迹"""
        state = initial_state.copy()
        trajectory = [state]
        cost = 0.0
        
        for t in range(self.horizon):
            # 动力学传播
            state = dynamics_model.step(controls[t], self.dt)
            trajectory.append(state.copy())
            
            # 计算即时成本
            cost += self._stage_cost(state, goal, controls[t], local_map)
            
        # 终端成本
        cost += self._terminal_cost(state, goal)
        
        return np.array(trajectory), cost
        
    def _stage_cost(self, state: np.ndarray, goal: np.ndarray,
                   control: np.ndarray, local_map) -> float:
        """即时成本函数"""
        pos = state[:3]
        vel = state[6:9]
        
        # 跟踪成本
        pos_error = pos - goal
        tracking_cost = pos_error.T @ self.Q_pos @ pos_error
        
        # 速度成本（减少能耗）
        vel_cost = vel.T @ self.Q_vel @ vel
        
        # 控制成本
        control_cost = control.T @ self.R @ control
        
        # 障碍物成本
        obstacle_cost = 0.0
        if local_map is not None:
            occ_prob = local_map.get_occupancy_probability(pos)
            obstacle_cost = 1000 * occ_prob**2  # 平方惩罚
            
        return tracking_cost + vel_cost + control_cost + obstacle_cost
        
    def _terminal_cost(self, state: np.ndarray, goal: np.ndarray) -> float:
        """终端成本"""
        pos = state[:3]
        pos_error = pos - goal
        return 50 * pos_error.T @ pos_error
        
    def _compute_weights(self, costs: np.ndarray) -> np.ndarray:
        """计算软最大权重"""
        exp_costs = np.exp(-(costs - np.min(costs)) / self.temperature)
        weights = exp_costs / np.sum(exp_costs)
        return weights
EOF

# ==================== src/safety/cbf_qp.py ====================
cat > auv_project/src/safety/cbf_qp.py << 'EOF'
"""
Control Barrier Function + Quadratic Programming 安全滤波器
确保控制输入在保证安全的情况下尽可能接近期望控制
"""
import numpy as np
import cvxpy as cp
from typing import List, Optional, Tuple, Callable

class CBFSafetyFilter:
    def __init__(self, config: dict):
        """
        初始化CBF-QP安全滤波器
        """
        self.config = config['safety']['cbf']
        self.barrier_distance = self.config['barrier_distance']
        self.alpha = self.config['alpha']  # CBF参数
        self.qp_weight_safety = self.config['qp_weight_safety']
        self.qp_weight_tracking = self.config['qp_weight_tracking']
        
        # 控制限制
        self.u_min = np.array([-100, -50, -50, -20, -30, -30])
        self.u_max = np.array([100, 50, 50, 20, 30, 30])
        
        # 安全约束列表
        self.barriers = []
        
    def filter_control(self, desired_control: np.ndarray, state: np.ndarray,
                      local_map: object) -> np.ndarray:
        """
        通过CBF-QP过滤期望控制输入
        输入:
            desired_control: 期望的6维控制输入 [Fx, Fy, Fz, Tx, Ty, Tz]
            state: AUV当前状态 [x, y, z, φ, θ, ψ, u, v, w, p, q, r]
            local_map: 局部地图用于障碍物检测
        返回:
            安全的控制输入
        """
        # 更新安全约束
        self._update_barriers(state, local_map)
        
        # 如果没有安全约束，直接返回期望控制
        if not self.barriers:
            return np.clip(desired_control, self.u_min, self.u_max)
            
        # 构造QP问题
        u = cp.Variable(6)
        
        # 目标函数：最小化与期望控制的偏差
        objective = cp.Minimize(
            self.qp_weight_tracking * cp.sum_squares(u - desired_control) +
            self.qp_weight_safety * cp.sum_squares(u)
        )
        
        constraints = []
        
        # 控制限制约束
        constraints.append(u >= self.u_min)
        constraints.append(u <= self.u_max)
        
        # CBF安全约束
        for barrier in self.barriers:
            h, dh_dx = barrier['h'], barrier['dh_dx']
            f, g = barrier['f'], barrier['g']
            
            # CBF约束: dh/dx * (f + g*u) >= -alpha * h
            constraints.append(dh_dx @ (f + g @ u) >= -self.alpha * h)
            
        # 求解QP
        prob = cp.Problem(objective, constraints)
        
        try:
            prob.solve(solver=cp.OSQP, verbose=False, eps_abs=1e-6, eps_rel=1e-6)
            
            if u.value is not None:
                return u.value
            else:
                # 求解失败，使用紧急策略
                return self._emergency_control(state)
                
        except Exception as e:
            print(f"CBF-QP求解失败: {e}")
            return self._emergency_control(state)
            
    def _update_barriers(self, state: np.ndarray, local_map: object):
        """更新当前的安全屏障函数"""
        self.barriers = []
        position = state[:3]
        
        # 从局部地图获取障碍物
        if local_map is not None:
            obstacle_points = local_map.get_obstacles()
            
            for obs_pos in obstacle_points:
                distance = np.linalg.norm(position - obs_pos)
                
                # 只考虑近距离障碍物
                if distance < self.barrier_distance * 2:
                    barrier = self._create_point_barrier(state, obs_pos)
                    self.barriers.append(barrier)
                    
        # 边界约束
        bounds = np.array([[-50, 50], [-50, 50], [-30, 0]])
        boundary_barriers = self._create_boundary_barriers(state, bounds)
        self.barriers.extend(boundary_barriers)
        
    def _create_point_barrier(self, state: np.ndarray, obstacle_pos: np.ndarray) -> dict:
        """为点障碍物创建屏障函数"""
        position = state[:3]
        velocity = state[6:9]
        
        # 屏障函数: h(x) = ||p - p_obs||^2 - d_safe^2
        diff = position - obstacle_pos
        h = np.linalg.norm(diff)**2 - self.barrier_distance**2
        
        # 梯度 dh/dx
        dh_dx = np.zeros(12)
        dh_dx[:3] = 2 * diff  # 位置梯度
        
        # 系统动力学线性化 (简化模型)
        f = np.zeros(12)
        f[:3] = velocity  # 位置动力学
        
        # 控制矩阵 (简化)
        g = np.zeros((12, 6))
        g[6:9, :3] = np.eye(3) / 185.0  # 力->加速度 (质量185kg)
        g[9:12, 3:] = np.eye(3)  # 力矩->角加速度 (简化)
        
        return {
            'h': h,
            'dh_dx': dh_dx,
            'f': f,
            'g': g,
            'type': 'obstacle'
        }
        
    def _create_boundary_barriers(self, state: np.ndarray, bounds: np.ndarray) -> List[dict]:
        """创建边界屏障函数"""
        barriers = []
        position = state[:3]
        velocity = state[6:9]
        
        # 系统动力学(简化)
        f = np.zeros(12)
        f[:3] = velocity
        
        g = np.zeros((12, 6))
        g[6:9, :3] = np.eye(3) / 185.0
        g[9:12, 3:] = np.eye(3)
        
        for i, (lower, upper) in enumerate(bounds):
            # 下边界
            h_lower = position[i] - lower - 1.0  # 1m安全距离
            if h_lower < 5.0:  # 只在接近边界时激活
                dh_dx = np.zeros(12)
                dh_dx[i] = 1.0
                
                barriers.append({
                    'h': h_lower,
                    'dh_dx': dh_dx,
                    'f': f,
                    'g': g,
                    'type': f'boundary_lower_{i}'
                })
                
            # 上边界
            h_upper = upper - position[i] - 1.0
            if h_upper < 5.0:
                dh_dx = np.zeros(12)
                dh_dx[i] = -1.0
                
                barriers.append({
                    'h': h_upper,
                    'dh_dx': dh_dx,
                    'f': f,
                    'g': g,
                    'type': f'boundary_upper_{i}'
                })
                
        return barriers
        
    def _emergency_control(self, state: np.ndarray) -> np.ndarray:
        """紧急停车控制"""
        velocity = state[6:]
        
        # 强制减速
        emergency_u = np.zeros(6)
        emergency_u[:3] = -np.sign(velocity[:3]) * 50  # 反向推力
        emergency_u[3:] = -np.sign(velocity[3:]) * 10  # 反向力矩
        
        return np.clip(emergency_u, self.u_min, self.u_max)
        
    def is_safe(self, state: np.ndarray, local_map: object) -> bool:
        """检查当前状态是否安全"""
        self._update_barriers(state, local_map)
        
        for barrier in self.barriers:
            if barrier['h'] <= 0:
                return False
                
        return True
        
    def get_safety_margin(self, state: np.ndarray, local_map: object) -> float:
        """获取安全裕度"""
        self._update_barriers(state, local_map)
        
        if not self.barriers:
            return float('inf')
            
        return min(barrier['h'] for barrier in self.barriers)
EOF

# ==================== src/irl/data_gen.py ====================
cat > auv_project/src/irl/data_gen.py << 'EOF'
"""
生成用于IRL训练的受约束B样条轨迹数据
创建多样化的训练轨迹，满足AUV动力学约束
"""
import numpy as np
from scipy.interpolate import BSpline
from typing import List, Tuple, Dict
import yaml
from ..utils.bspline import BSplineCurve

class TrajectoryGenerator:
    def __init__(self, config_path: str = "configs/default.yaml"):
        """
        初始化轨迹生成器
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.bounds = np.array(self.config['environment']['bounds'])
        self.v_max = self.config['planner']['chomp']['velocity_limit']
        self.omega_max = self.config['planner']['chomp']['angular_velocity_limit']
        self.kappa_max = self.config['planner']['chomp']['curvature_limit']
        
        # 轨迹参数
        self.min_length = 20.0  # 最小轨迹长度
        self.max_length = 80.0  # 最大轨迹长度
        self.dt = 0.1
        
    def generate_training_dataset(self, num_trajectories: int = 1000) -> Dict:
        """
        生成完整的训练数据集
        返回:
            包含轨迹、状态、控制输入的数据字典
        """
        trajectories = []
        states = []
        controls = []
        
        print(f"生成 {num_trajectories} 条训练轨迹...")
        
        for i in range(num_trajectories):
            if i % 100 == 0:
                print(f"已生成 {i}/{num_trajectories} 条轨迹")
                
            # 生成单条轨迹
            traj_data = self._generate_single_trajectory()
            
            if traj_data is not None:
                trajectories.append(traj_data['trajectory'])
                states.append(traj_data['states'])
                controls.append(traj_data['controls'])
                
        dataset = {
            'trajectories': trajectories,
            'states': states,
            'controls': controls,
            'config': self.config
        }
        
        return dataset
        
    def _generate_single_trajectory(self) -> Dict:
        """生成单条约束轨迹"""
        # 随机生成轨迹类型
        traj_type = np.random.choice([
            'straight_line', 'spiral', 'zigzag', 'smooth_curve', 'complex_maneuver'
        ])
        
        # 根据类型生成关键点
        if traj_type == 'straight_line':
            waypoints = self._generate_straight_line()
        elif traj_type == 'spiral':
            waypoints = self._generate_spiral()
        elif traj_type == 'zigzag':
            waypoints = self._generate_zigzag()
        elif traj_type == 'smooth_curve':
            waypoints = self._generate_smooth_curve()
        else:
            waypoints = self._generate_complex_maneuver()
            
        if waypoints is None or len(waypoints) < 3:
            return None
            
        # B样条拟合
        bspline = BSplineCurve(degree=3)
        try:
            trajectory = bspline.fit_curve(waypoints, num_points=200)
        except:
            return None
            
        # 检查并修正约束违反
        trajectory = self._enforce_constraints(trajectory)
        
        # 生成状态和控制序列
        states, controls = self._generate_state_control_sequence(trajectory)
        
        return {
            'trajectory': trajectory,
            'states': states,
            'controls': controls,
            'waypoints': waypoints,
            'type': traj_type
        }
        
    def _generate_straight_line(self) -> np.ndarray:
        """生成直线轨迹关键点"""
        start = self._random_point_in_bounds()
        direction = np.random.randn(3)
        direction /= np.linalg.norm(direction)
        
        length = np.random.uniform(self.min_length, self.max_length)
        end = start + direction * length
        
        # 确保终点在边界内
        end = np.clip(end, self.bounds[:, 0] + 2, self.bounds[:, 1] - 2)
        
        return np.array([start, (start + end) / 2, end])
        
    def _generate_spiral(self) -> np.ndarray:
        """生成螺旋轨迹"""
        center = self._random_point_in_bounds()
        radius_start = np.random.uniform(5, 15)
        radius_end = np.random.uniform(2, radius_start)
        height_change = np.random.uniform(-10, 10)
        
        n_turns = np.random.uniform(1, 3)
        n_points = 8
        
        waypoints = []
        for i in range(n_points):
            t = i / (n_points - 1)
            theta = 2 * np.pi * n_turns * t
            radius = radius_start + (radius_end - radius_start) * t
            
            x = center[0] + radius * np.cos(theta)
            y = center[1] + radius * np.sin(theta)
            z = center[2] + height_change * t
            
            waypoints.append([x, y, z])
            
        return np.array(waypoints)
        
    def _generate_zigzag(self) -> np.ndarray:
        """生成之字形轨迹"""
        start = self._random_point_in_bounds()
        direction = np.random.randn(2)  # 主要在水平面
        direction /= np.linalg.norm(direction)
        
        n_segments = np.random.randint(3, 7)
        segment_length = np.random.uniform(8, 15)
        amplitude = np.random.uniform(5, 10)
        
        waypoints = [start]
        current_pos = start.copy()
        perpendicular = np.array([-direction[1], direction[0], 0])
        
        for i in range(n_segments):
            # 交替左右偏移
            sign = (-1) ** i
            next_pos = current_pos + direction * segment_length
            next_pos[:2] += sign * amplitude * perpendicular[:2]
            next_pos[2] += np.random.uniform(-2, 2)  # 轻微高度变化
            
            waypoints.append(next_pos)
            current_pos = next_pos
            
        return np.array(waypoints)
        
    def _generate_smooth_curve(self) -> np.ndarray:
        """生成平滑曲线"""
        n_points = np.random.randint(5, 9)
        waypoints = []
        
        # 生成平滑变化的关键点
        for i in range(n_points):
            if i == 0:
                point = self._random_point_in_bounds()
            else:
                # 基于前一点生成，确保连续性
                direction = np.random.randn(3)
                direction /= np.linalg.norm(direction)
                distance = np.random.uniform(8, 20)
                
                point = waypoints[-1] + direction * distance
                point = np.clip(point, self.bounds[:, 0] + 2, self.bounds[:, 1] - 2)
                
            waypoints.append(point)
            
        return np.array(waypoints)
        
    def _generate_complex_maneuver(self) -> np.ndarray:
        """生成复杂机动轨迹"""
        # 结合多种机动
        maneuvers = []
        
        # 添加急转弯
        center = self._random_point_in_bounds()
        radius = np.random.uniform(3, 8)
        
        n_arc_points = 5
        start_angle = np.random.uniform(0, 2*np.pi)
        end_angle = start_angle + np.random.uniform(np.pi/2, np.pi)
        
        for i in range(n_arc_points):
            t = i / (n_arc_points - 1)
            angle = start_angle + (end_angle - start_angle) * t
            
            x = center[0] + radius * np.cos(angle)
            y = center[1] + radius * np.sin(angle)
            z = center[2] + np.random.uniform(-2, 2)
            
            maneuvers.append([x, y, z])
            
        return np.array(maneuvers)
        
    def _random_point_in_bounds(self) -> np.ndarray:
        """在边界内生成随机点"""
        # 留出安全边界
        safe_bounds = self.bounds.copy()
        safe_bounds[:, 0] += 5
        safe_bounds[:, 1] -= 5
        
        return np.random.uniform(safe_bounds[:, 0], safe_bounds[:, 1])
        
    def _enforce_constraints(self, trajectory: np.ndarray) -> np.ndarray:
        """强制执行动力学约束"""
        # 计算速度和曲率
        velocities = np.gradient(trajectory, self.dt, axis=0)
        speed = np.linalg.norm(velocities, axis=1)
        
        # 速度约束
        speed_violations = speed > self.v_max
        if np.any(speed_violations):
            # 重新参数化时间
            scale_factor = self.v_max / np.max(speed)
            self.dt *= (1 / scale_factor)
            
        # 曲率约束（简化处理）
        constrained_traj = trajectory.copy()
        
        # 平滑处理减少尖锐转弯
        for _ in range(3):  # 多次平滑
            for i in range(1, len(constrained_traj) - 1):
                constrained_traj[i] = (constrained_traj[i-1] + 
                                     2*constrained_traj[i] + 
                                     constrained_traj[i+1]) / 4
                                     
        return constrained_traj
        
    def _generate_state_control_sequence(self, trajectory: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """从轨迹生成状态和控制序列"""
        n_points = len(trajectory)
        states = np.zeros((n_points, 12))
        controls = np.zeros((n_points-1, 6))
        
        # 位置
        states[:, :3] = trajectory
        
        # 速度（数值微分）
        for i in range(1, n_points):
            states[i, 6:9] = (trajectory[i] - trajectory[i-1]) / self.dt
            
        # 姿态（基于速度方向）
        for i in range(1, n_points):
            vel = states[i, 6:9]
            if np.linalg.norm(vel) > 0.1:
                # 偏航角指向速度方向
                states[i, 5] = np.arctan2(vel[1], vel[0])
                # 俯仰角
                states[i, 4] = np.arcsin(vel[2] / np.linalg.norm(vel))
                
        # 简化控制计算（PD控制器逆推）
        for i in range(n_points-1):
            # 期望加速度
            if i < n_points-2:
                accel = (states[i+2, 6:9] - states[i, 6:9]) / (2*self.dt)
            else:
                accel = np.zeros(3)
                
            # 简化的力映射
            controls[i, :3] = accel * 185.0  # 质量
            
        return states, controls
        
    def save_dataset(self, dataset: Dict, filename: str):
        """保存数据集"""
        np.savez_compressed(filename, **dataset)
        print(f"数据集已保存到: {filename}")
        
    def load_dataset(self, filename: str) -> Dict:
        """加载数据集"""
        data = np.load(filename, allow_pickle=True)
        return {key: data[key] for key in data.files}
EOF

# ==================== src/irl/irl_agent.py ====================
cat > auv_project/src/irl/irl_agent.py << 'EOF'
"""
积分强化学习(IRL) Actor-Critic智能体
用于学习AUV路径跟踪控制策略
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from collections import deque
import random
from typing import Dict, Tuple, List, Optional

class ActorNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int]):
        """
        Actor网络 - 策略网络
        """
        super(ActorNetwork, self).__init__()
        
        layers = []
        input_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(0.1)
            ])
            input_dim = hidden_dim
            
        # 输出层
        layers.append(nn.Linear(input_dim, action_dim))
        layers.append(nn.Tanh())  # 输出范围[-1, 1]
        
        self.network = nn.Sequential(*layers)
        
        # 动作缩放参数
        self.action_scale = torch.FloatTensor([100, 50, 50, 20, 30, 30])
        
    def forward(self, state):
        """前向传播"""
        action = self.network(state)
        # 缩放到实际控制范围
        return action * self.action_scale
        
class CriticNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int]):
        """
        Critic网络 - 价值网络
        """
        super(CriticNetwork, self).__init__()
        
        # 状态编码器
        state_layers = []
        input_dim = state_dim
        for i, hidden_dim in enumerate(hidden_dims[:-1]):
            state_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim) if i == 0 else nn.Identity(),
                nn.Dropout(0.1)
            ])
            input_dim = hidden_dim
            
        self.state_encoder = nn.Sequential(*state_layers)
        
        # 动作编码器
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, hidden_dims[-1]//2),
            nn.ReLU()
        )
        
        # 融合层
        fusion_dim = input_dim + hidden_dims[-1]//2
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dims[-1]),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dims[-1], 1)
        )
        
    def forward(self, state, action):
        """前向传播"""
        state_features = self.state_encoder(state)
        action_features = self.action_encoder(action)
        
        # 特征融合
        combined = torch.cat([state_features, action_features], dim=1)
        q_value = self.fusion(combined)
        
        return q_value
        
class ReplayBuffer:
    def __init__(self, capacity: int):
        """经验回放缓冲区"""
        self.buffer = deque(maxlen=capacity)
        
    def push(self, state, action, reward, next_state, done):
        """添加经验"""
        self.buffer.append((state, action, reward, next_state, done))
        
    def sample(self, batch_size: int):
        """采样批次"""
        batch = random.sample(self.buffer, batch_size)

        return tuple(zip(*batch))
        
    def __len__(self):
        return len(self.buffer)

class IRLAgent:
    def __init__(self, config: dict):
        """
        IRL智能体初始化
        """
        self.config = config['irl']
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 网络参数
        self.state_dim = 15  # [pos(3), vel(3), ang(3), ang_vel(3), goal_relative(3)]
        self.action_dim = 6   # [Fx, Fy, Fz, Tx, Ty, Tz]
        self.hidden_dims = self.config['hidden_dims']
        
        # 创建网络
        self.actor = ActorNetwork(self.state_dim, self.action_dim, self.hidden_dims).to(self.device)
        self.critic1 = CriticNetwork(self.state_dim, self.action_dim, self.hidden_dims).to(self.device)
        self.critic2 = CriticNetwork(self.state_dim, self.action_dim, self.hidden_dims).to(self.device)
        
        # 目标网络
        self.target_actor = ActorNetwork(self.state_dim, self.action_dim, self.hidden_dims).to(self.device)
        self.target_critic1 = CriticNetwork(self.state_dim, self.action_dim, self.hidden_dims).to(self.device)
        self.target_critic2 = CriticNetwork(self.state_dim, self.action_dim, self.hidden_dims).to(self.device)
        
        # 复制参数到目标网络
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())
        
        # 优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.config['actor_lr'])
        self.critic1_optimizer = optim.Adam(self.critic1.parameters(), lr=self.config['critic_lr'])
        self.critic2_optimizer = optim.Adam(self.critic2.parameters(), lr=self.config['critic_lr'])
        
        # 经验回放
        self.replay_buffer = ReplayBuffer(self.config['buffer_size'])
        
        # 训练参数
        self.gamma = self.config['gamma']
        self.tau = self.config['tau']
        self.batch_size = self.config['batch_size']
        
        # 训练状态
        self.training_step = 0
        self.episode_reward = 0
        
        # 噪声参数
        self.noise_std = 0.2
        self.noise_clip = 0.5
        
    def get_action(self, state: np.ndarray, add_noise: bool = False) -> np.ndarray:
        """获取动作"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action = self.actor(state_tensor).cpu().numpy()[0]
            
        if add_noise:
            # 添加探索噪声
            noise = np.random.normal(0, self.noise_std, size=self.action_dim)
            noise = np.clip(noise, -self.noise_clip, self.noise_clip)
            action = action + noise
            
        return action
        
    def store_transition(self, state, action, reward, next_state, done):
        """存储经验"""
        self.replay_buffer.push(state, action, reward, next_state, done)
        
    def train(self) -> Dict[str, float]:
        """训练智能体"""
        if len(self.replay_buffer) < self.batch_size:
            return {}
            
        # 采样批次
        batch = self.replay_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones = batch
        
        # 转换为tensor
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.FloatTensor(np.array(actions)).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.BoolTensor(dones).unsqueeze(1).to(self.device)
        
        # 更新Critic
        critic_loss = self._update_critic(states, actions, rewards, next_states, dones)
        
        # 延迟更新Actor（TD3策略）
        actor_loss = 0
        if self.training_step % 2 == 0:
            actor_loss = self._update_actor(states)
            self._soft_update_target_networks()
            
        self.training_step += 1
        
        return {
            'critic_loss': critic_loss,
            'actor_loss': actor_loss,
            'training_step': self.training_step
        }
        
    def _update_critic(self, states, actions, rewards, next_states, dones):
        """更新Critic网络"""
        with torch.no_grad():
            # 目标动作（带噪声）
            target_actions = self.target_actor(next_states)
            noise = torch.normal(0, self.noise_std, size=target_actions.shape).to(self.device)
            noise = torch.clamp(noise, -self.noise_clip, self.noise_clip)
            target_actions = target_actions + noise
            
            # 目标Q值（取最小值）
            target_q1 = self.target_critic1(next_states, target_actions)
            target_q2 = self.target_critic2(next_states, target_actions)
            target_q = torch.min(target_q1, target_q2)
            
            # 计算目标
            target = rewards + (1 - dones.float()) * self.gamma * target_q
            
        # 当前Q值
        current_q1 = self.critic1(states, actions)
        current_q2 = self.critic2(states, actions)
        
        # Critic损失
        critic1_loss = F.mse_loss(current_q1, target)
        critic2_loss = F.mse_loss(current_q2, target)
        critic_loss = critic1_loss + critic2_loss
        
        # 更新Critic1
        self.critic1_optimizer.zero_grad()
        critic1_loss.backward(retain_graph=True)
        torch.nn.utils.clip_grad_norm_(self.critic1.parameters(), 1.0)
        self.critic1_optimizer.step()
        
        # 更新Critic2
        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic2.parameters(), 1.0)
        self.critic2_optimizer.step()
        
        return critic_loss.item()
        
    def _update_actor(self, states):
        """更新Actor网络"""
        # Actor损失：最大化Q1值
        actions = self.actor(states)
        actor_loss = -self.critic1(states, actions).mean()
        
        # 更新Actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()
        
        return actor_loss.item()
        
    def _soft_update_target_networks(self):
        """软更新目标网络"""
        for target_param, param in zip(self.target_actor.parameters(), self.actor.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            
        for target_param, param in zip(self.target_critic1.parameters(), self.critic1.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            
        for target_param, param in zip(self.target_critic2.parameters(), self.critic2.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            
    def save_model(self, path: str):
        """保存模型"""
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic1_state_dict': self.critic1.state_dict(),
            'critic2_state_dict': self.critic2.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic1_optimizer_state_dict': self.critic1_optimizer.state_dict(),
            'critic2_optimizer_state_dict': self.critic2_optimizer.state_dict(),
            'training_step': self.training_step,
            'config': self.config
        }, path)
        
    def load_model(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic1.load_state_dict(checkpoint['critic1_state_dict'])
        self.critic2.load_state_dict(checkpoint['critic2_state_dict'])
        
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic1_optimizer.load_state_dict(checkpoint['critic1_optimizer_state_dict'])
        self.critic2_optimizer.load_state_dict(checkpoint['critic2_optimizer_state_dict'])
        
        self.training_step = checkpoint['training_step']
        
        # 更新目标网络
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())
EOF

# ==================== src/utils/bspline.py ====================
cat > auv_project/src/utils/bspline.py << 'EOF'
"""
B-spline曲线拟合与时间参数化工具
用于生成平滑的AUV轨迹
"""
import numpy as np
from scipy.interpolate import splprep, splev, BSpline
from scipy.optimize import minimize
from typing import List, Tuple, Optional

class BSplineCurve:
    def __init__(self, degree: int = 3):
        """
        初始化B样条曲线生成器
        """
        self.degree = degree
        self.knots = None
        self.control_points = None
        self.dimension = 3
        
    def fit_curve(self, waypoints: np.ndarray, 
                  num_points: int = 100, 
                  smoothness: float = 0.0) -> np.ndarray:
        """
        通过给定路径点拟合B样条曲线
        输入:
            waypoints: 路径关键点 [N, 3]
            num_points: 插值点数量
            smoothness: 平滑参数 (0=严格通过点, >0=更平滑)
        返回:
            平滑轨迹点 [num_points, 3]
        """
        if len(waypoints) < self.degree + 1:
            raise ValueError(f"至少需要 {self.degree + 1} 个关键点")
            
        # 参数化路径点
        t_params = self._parameterize_points(waypoints)
        
        try:
            # 使用scipy的splprep进行B样条拟合
            tck, u = splprep([waypoints[:, 0], waypoints[:, 1], waypoints[:, 2]], 
                           u=t_params, s=smoothness, k=self.degree)
            
            # 生成密集的参数点
            u_new = np.linspace(0, 1, num_points)
            
            # 计算样条曲线上的点
            trajectory = np.array(splev(u_new, tck)).T
            
            return trajectory
            
        except Exception as e:
            print(f"B样条拟合失败: {e}")
            # 降级到线性插值
            return self._linear_interpolate(waypoints, num_points)
            
    def _parameterize_points(self, points: np.ndarray) -> np.ndarray:
        """
        弦长参数化路径点
        """
        distances = np.zeros(len(points))
        for i in range(1, len(points)):
            distances[i] = distances[i-1] + np.linalg.norm(points[i] - points[i-1])
            
        # 归一化到[0, 1]
        if distances[-1] > 0:
            return distances / distances[-1]
        else:
            return np.linspace(0, 1, len(points))
            
    def _linear_interpolate(self, waypoints: np.ndarray, num_points: int) -> np.ndarray:
        """线性插值作为备选方案"""
        t_old = np.linspace(0, 1, len(waypoints))
        t_new = np.linspace(0, 1, num_points)
        
        trajectory = np.zeros((num_points, 3))
        for dim in range(3):
            trajectory[:, dim] = np.interp(t_new, t_old, waypoints[:, dim])
            
        return trajectory
        
    def compute_derivatives(self, trajectory: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算轨迹的一阶和二阶导数（速度和加速度）
        """
        velocity = np.gradient(trajectory, dt, axis=0)
        acceleration = np.gradient(velocity, dt, axis=0)
        
        return velocity, acceleration
        
    def enforce_velocity_constraints(self, trajectory: np.ndarray, 
                                   max_velocity: float, dt: float) -> Tuple[np.ndarray, float]:
        """
        通过重新参数化确保速度约束
        返回: (新轨迹, 新时间步长)
        """
        # 计算当前速度
        velocities = np.gradient(trajectory, dt, axis=0)
        speeds = np.linalg.norm(velocities, axis=1)
        
        max_speed = np.max(speeds)
        if max_speed <= max_velocity:
            return trajectory, dt
            
        # 计算新的时间步长
        scale_factor = max_speed / max_velocity
        new_dt = dt * scale_factor
        
        return trajectory, new_dt
        
    def enforce_curvature_constraints(self, trajectory: np.ndarray, 
                                    max_curvature: float, dt: float) -> np.ndarray:
        """
        通过局部平滑确保曲率约束
        """
        # 计算曲率
        velocity = np.gradient(trajectory, dt, axis=0)
        acceleration = np.gradient(velocity, dt, axis=0)
        
        # 3D曲率计算
        cross_product = np.cross(velocity, acceleration)
        curvatures = np.linalg.norm(cross_product, axis=1) / (np.linalg.norm(velocity, axis=1)**3 + 1e-10)
        
        # 找到违反约束的点
        violation_mask = curvatures > max_curvature
        
        if not np.any(violation_mask):
            return trajectory
            
        # 局部平滑违反约束的区域
        smoothed_trajectory = trajectory.copy()
        
        for i in np.where(violation_mask)[0]:
            if 0 < i < len(trajectory) - 1:
                # 三点平均平滑
                weight_center = 0.5
                weight_neighbor = 0.25
                
                smoothed_trajectory[i] = (weight_center * trajectory[i] + 
                                        weight_neighbor * trajectory[i-1] + 
                                        weight_neighbor * trajectory[i+1])
                                        
        return smoothed_trajectory
        
    def time_parameterization(self, trajectory: np.ndarray, 
                            velocity_limits: np.ndarray,
                            acceleration_limits: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        时间最优参数化
        返回: (时间序列, 速度轮廓)
        """
        n_points = len(trajectory)
        times = np.zeros(n_points)
        
        for i in range(1, n_points):
            # 计算段长度
            segment_length = np.linalg.norm(trajectory[i] - trajectory[i-1])
            
            # 基于速度限制的最小时间
            min_time_vel = segment_length / np.min(velocity_limits)
            
            # 基于加速度限制的最小时间（简化估计）
            min_time_acc = np.sqrt(2 * segment_length / np.min(acceleration_limits))
            
            # 选择较大值保证约束满足
            segment_time = max(min_time_vel, min_time_acc, 0.01)  # 最小0.01s
            
            times[i] = times[i-1] + segment_time
            
        # 计算速度轮廓
        velocities = np.zeros((n_points, 3))
        for i in range(1, n_points):
            dt = times[i] - times[i-1]
            velocities[i] = (trajectory[i] - trajectory[i-1]) / dt
            
        return times, velocities

class TrajectoryOptimizer:
    """轨迹优化器，结合B样条与约束优化"""
    
    def __init__(self, config: dict):
        self.config = config
        self.bspline = BSplineCurve()
        
        # 约束参数
        self.v_max = config['planner']['chomp']['velocity_limit']
        self.omega_max = config['planner']['chomp']['angular_velocity_limit']
        self.kappa_max = config['planner']['chomp']['curvature_limit']
        
    def optimize_trajectory(self, waypoints: np.ndarray,
                          collision_check_func: callable,
                          max_iterations: int = 50) -> np.ndarray:
        """
        综合优化轨迹：B样条拟合 + 约束满足 + 避障
        """
        # 初始B样条拟合
        trajectory = self.bspline.fit_curve(waypoints, num_points=100)
        
        for iteration in range(max_iterations):
            # 约束投影
            trajectory = self._project_constraints(trajectory)
            
            # 避障优化
            trajectory = self._obstacle_avoidance_step(trajectory, collision_check_func)
            
            # 收敛检查
            if iteration > 0:
                change = np.linalg.norm(trajectory - prev_trajectory)
                if change < 1e-3:
                    break
                    
            prev_trajectory = trajectory.copy()
            
        return trajectory
        
    def _project_constraints(self, trajectory: np.ndarray) -> np.ndarray:
        """投影到约束空间"""
        dt = 0.1
        
        # 速度约束
        trajectory, dt = self.bspline.enforce_velocity_constraints(
            trajectory, self.v_max, dt
        )
        
        # 曲率约束
        trajectory = self.bspline.enforce_curvature_constraints(
            trajectory, self.kappa_max, dt
        )
        
        return trajectory
        
    def _obstacle_avoidance_step(self, trajectory: np.ndarray, 
                               collision_check_func: callable) -> np.ndarray:
        """一步避障优化"""
        optimized_trajectory = trajectory.copy()
        
        for i in range(len(trajectory)):
            if collision_check_func(trajectory[i]):
                # 寻找最近的安全位置
                safe_point = self._find_nearest_safe_point(
                    trajectory[i], collision_check_func
                )
                optimized_trajectory[i] = safe_point
                
        return optimized_trajectory
        
    def _find_nearest_safe_point(self, point: np.ndarray, 
                               collision_check_func: callable) -> np.ndarray:
        """寻找最近安全点"""
        # 在球面上搜索安全位置
        search_radius = 1.0
        max_radius = 5.0
        
        while search_radius <= max_radius:
            # 随机搜索
            for _ in range(20):
                direction = np.random.randn(3)
                direction /= np.linalg.norm(direction)
                candidate = point + direction * search_radius
                
                if not collision_check_func(candidate):
                    return candidate
                    
            search_radius += 0.5
            
        # 如果找不到，返回原点（需要进一步处理）
        return point
EOF

# ==================== src/experiments/train_irl.py ====================
cat > auv_project/src/experiments/train_irl.py << 'EOF'
"""
IRL智能体训练脚本
训练AUV轨迹跟踪控制策略
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
import yaml
from datetime import datetime

# 添加项目路径
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from src.simulator.auv_6dof import AUV6DOF
from src.simulator.environment import UnderwaterEnvironment
from src.irl.irl_agent import IRLAgent
from src.irl.data_gen import TrajectoryGenerator
from src.utils.common import setup_logger, Visualizer
from src.safety.cbf_qp import CBFSafetyFilter

class IRLTrainer:
    def __init__(self, config_path: str = "configs/default.yaml"):
        """初始化IRL训练器"""
        # 加载配置
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        # 初始化组件
        self.auv = AUV6DOF(self.config)
        self.environment = UnderwaterEnvironment(self.config)
        self.agent = IRLAgent(self.config)
        self.trajectory_gen = TrajectoryGenerator(config_path)
        self.safety_filter = CBFSafetyFilter(self.config)
        
        # 训练参数
        self.max_episodes = self.config['irl']['training_episodes']
        self.max_steps_per_episode = 500
        
        # 日志和可视化
        self.logger = setup_logger('IRL_Trainer', 'results/training.log')
        self.visualizer = Visualizer()
        
        # 训练统计
        self.episode_rewards = []
        self.training_losses = []
        
    def train(self):
        """执行训练"""
        self.logger.info(f"开始IRL训练，共{self.max_episodes}个回合")
        
        for episode in tqdm(range(self.max_episodes), desc="训练进度"):
            episode_reward = self._train_episode(episode)
            self.episode_rewards.append(episode_reward)
            
            # 定期评估和保存
            if (episode + 1) % 100 == 0:
                self._evaluate_and_log(episode + 1)
                self._save_checkpoint(episode + 1)
                
            # 定期更新可视化
            if (episode + 1) % 200 == 0:
                self._update_visualization()
                
        # 保存最终模型
        self._save_final_model()
        self.logger.info("训练完成！")
        
    def _train_episode(self, episode: int) -> float:
        """训练单个回合"""
        # 生成训练轨迹
        trajectory_data = self.trajectory_gen._generate_single_trajectory()
        if trajectory_data is None:
            return 0.0
            
        reference_trajectory = trajectory_data['trajectory']
        
        # 初始化环境
        start_pos = reference_trajectory[0]
        self.auv.set_state(np.concatenate([start_pos, np.zeros(9)]))
        
        episode_reward = 0.0
        step = 0
        
        while step < len(reference_trajectory) - 1 and step < self.max_steps_per_episode:
            # 获取当前状态
            current_state = self.auv.get_state()
            
            # 构造观察状态（位置、速度、目标相对位置等）
            observation = self._construct_observation(current_state, reference_trajectory, step)
            
            # 智能体选择动作
            action = self.agent.get_action(observation, add_noise=True)
            
            # 安全过滤
            safe_action = self.safety_filter.filter_control(
                action, current_state, None  # 简化版本，没有局部地图
            )
            
            # 执行动作
            next_state = self.auv.step(safe_action, 0.1)
            
            # 计算奖励
            reward = self._compute_reward(current_state, next_state, 
                                        reference_trajectory[step+1], safe_action)
            
            # 构造下一个观察
            next_observation = self._construct_observation(next_state, reference_trajectory, step+1)
            
            # 存储经验
            done = (step >= len(reference_trajectory) - 2)
            self.agent.store_transition(observation, action, reward, next_observation, done)
            
            # 训练智能体
            if len(self.agent.replay_buffer) > self.agent.batch_size:
                training_info = self.agent.train()
                if training_info:
                    self.training_losses.append(training_info)
                    
            episode_reward += reward
            step += 1
            
            if done:
                break
                
        return episode_reward
        
    def _construct_observation(self, state: np.ndarray, 
                             reference_trajectory: np.ndarray, step: int) -> np.ndarray:
        """构造智能体观察状态"""
        pos = state[:3]
        vel = state[6:9]
        ang = state[3:6] 
        ang_vel = state[9:12]
        
        # 目标点（当前和未来几步）
        if step < len(reference_trajectory):
            current_goal = reference_trajectory[step]
        else:
            current_goal = reference_trajectory[-1]
            
        goal_relative = current_goal - pos
        
        # 构造15维观察向量
        observation = np.concatenate([
            pos,           # 当前位置 (3)
            vel,           # 当前速度 (3)
            ang,           # 当前姿态 (3)
            ang_vel,       # 当前角速度 (3)
            goal_relative  # 目标相对位置 (3)
        ])
        
        return observation
        
    def _compute_reward(self, current_state: np.ndarray, next_state: np.ndarray,
                       target_pos: np.ndarray, action: np.ndarray) -> float:
        """计算奖励函数"""
        current_pos = current_state[:3]
        next_pos = next_state[:3]
        
        # 距离误差奖励
        current_error = np.linalg.norm(current_pos - target_pos)
        next_error = np.linalg.norm(next_pos - target_pos)
        tracking_reward = (current_error - next_error) * 10  # 接近目标奖励
        
        # 位置跟踪奖励
        position_reward = -next_error * 2
        
        # 速度惩罚（能耗）
        velocity = next_state[6:9]
        velocity_penalty = -0.1 * np.linalg.norm(velocity)**2
        
        # 控制惩罚
        control_penalty = -0.01 * np.linalg.norm(action)**2
        
        # 稳定性奖励
        angular_vel = next_state[9:12]
        stability_penalty = -0.05 * np.linalg.norm(angular_vel)**2
        
        # 边界惩罚
        bounds = np.array(self.config['environment']['bounds'])
        boundary_penalty = 0
        for i in range(3):
            if next_pos[i] < bounds[i, 0] + 2 or next_pos[i] > bounds[i, 1] - 2:
                boundary_penalty -= 10
                
        total_reward = (tracking_reward + position_reward + velocity_penalty + 
                       control_penalty + stability_penalty + boundary_penalty)
        
        return total_reward
        
    def _evaluate_and_log(self, episode: int):
        """评估和记录"""
        recent_rewards = self.episode_rewards[-100:]
        avg_reward = np.mean(recent_rewards)
        
        self.logger.info(f"回合 {episode}: 平均奖励 = {avg_reward:.2f}")
        
        # 计算训练损失
        if self.training_losses:
            recent_losses = self.training_losses[-100:]
            avg_critic_loss = np.mean([loss.get('critic_loss',