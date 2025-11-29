import math
import os
import threading

import numpy as np
import rclpy
import torch
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from sensor_msgs.msg import JointState
from geometry_msgs.msg import WrenchStamped
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

package_name = "rl"

default_joint_positions = np.array(
    [0, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0]
)
scale = 0.1

FORCE_MDOE = False


class RlControllerNode(Node):
    def __init__(self):
        super().__init__("rl_controller_node")

        self.joint_names = [
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ]

        self.pos = None
        self.vel = None
        self.obs_lock = threading.Lock()
        self.ft_obs_lock = threading.Lock()

        package_share_directory = get_package_share_directory(package_name)
        model_path = os.path.join(package_share_directory, "policy", "peg.pt")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            self.model = torch.jit.load(model_path).to(self.device)
            self.get_logger().info(f"Loaded model from {model_path} on {self.device}")
        except Exception as e:
            self.get_logger().error(f"Failed to load model from {model_path}: {e}")
            raise

        self.last_action = torch.zeros(
            (1, len(self.joint_names)), dtype=torch.float32, device=self.device
        )

        self.hole_position = torch.tensor(
            [[0.3, 0.0, 0.0]],
            dtype=torch.float32,
            device=self.device,
        )

        self.subscription = self.create_subscription(
            JointState, "/joint_states", self.observation_callback, 10
        )
        if FORCE_MDOE:
            self.wrench = None
            self.ft_subscription = self.create_subscription(
                WrenchStamped,
                "/force_torque_sensor_broadcaster/wrench",
                self.ft_observation_callback,
                10,
            )
        self.get_logger().info("Subscription to /joint_states created")

        self.action_publisher = self.create_publisher(
            JointTrajectory, "/scaled_joint_trajectory_controller/joint_trajectory", 10
        )
        self.get_logger().info(
            "Publisher to /scaled_joint_trajectory_controller/joint_trajectory created"
        )

        self.max_vel = 0.7
        self.counter = 0
        self.decimation = 2
        self.step = 1.0 / 60.0
        self.control_timer = self.create_timer(self.step, self.action_callback)
        self.get_logger().info(f"Control loop timer started at {1.0 / self.step} Hz")

    def observation_callback(self, msg):
        with self.obs_lock:
            try:
                name_map = {name: i for i, name in enumerate(msg.name)}
                pos = []
                vel = []
                for name in self.joint_names:
                    pos.append(msg.position[name_map[name]])
                    vel.append(msg.velocity[name_map[name]])
                vel += [0.0, 0.0]
                pos = (np.array(pos) - default_joint_positions).tolist() + [
                    -0.023,
                    -0.011,
                ]
                self.pos = torch.tensor([pos], dtype=torch.float32, device=self.device)
                self.vel = torch.tensor([vel], dtype=torch.float32, device=self.device)
            except KeyError:
                self.get_logger().warn(
                    "Could not find all joint names in /joint_states"
                )

    def ft_observation_callback(self, msg):
        with self.ft_obs_lock:
            try:
                self.wrench = torch.tensor(
                    [
                        [
                            msg.wrench.force.x,
                            msg.wrench.force.y,
                            msg.wrench.force.z,
                            msg.wrench.torque.x,
                            msg.wrench.torque.y,
                            msg.wrench.torque.z,
                        ]
                    ],
                    dtype=torch.float32,
                    device=self.device,
                )
            except Exception as e:
                raise e

    def action_callback(self):
        with self.obs_lock:
            if self.pos is None or self.vel is None:
                return

            if self.counter % self.decimation != 0:
                return

            if FORCE_MDOE:
                obs_tensor = obs_tensor = torch.cat(
                    (
                        self.pos,
                        self.vel,
                        self.wrench,
                        self.hole_position,
                        self.last_action,
                    ),
                    dim=1,
                )
            else:
                obs_tensor = torch.cat(
                    (self.pos, self.vel, self.hole_position, self.last_action), dim=1
                )

            self.get_logger().info("Running control")
            self.get_logger().info(f"Observation tensor: {obs_tensor}")

            with torch.no_grad():
                action = self.model(obs_tensor)

            self.last_action = action
            action = action.squeeze().cpu().numpy()
            action = default_joint_positions + (action * scale)
            self.get_logger().info(f"Predicted action: {action}")
            pos = self.pos.cpu().numpy()
            duration = (
                np.max(np.abs(action - pos[0, :-2] + default_joint_positions))
                / self.max_vel
            )
            sec = int(duration)
            nanosec = int((duration - sec) * 1e9)

            # Publish the action
            action_msg = JointTrajectory()
            action_msg.header.stamp = self.get_clock().now().to_msg()
            action_msg.joint_names = self.joint_names

            point = JointTrajectoryPoint()
            point.positions = action.tolist()
            point.time_from_start = Duration(sec=sec, nanosec=nanosec)

            action_msg.points.append(point)
            self.action_publisher.publish(action_msg)


def main():
    rclpy.init()
    node = RlControllerNode()
    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
