"""Combine odometry and timestamped object detections in the odometry frame."""

from collections import deque
from threading import Lock

import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from scipy.spatial.transform import Rotation
from std_msgs.msg import Float32MultiArray


def pose_row(position, rotation):
    return np.r_[position, rotation.as_euler("xyz")[2], rotation.as_quat()]


def measured_pose(pose):
    p, q = pose.position, pose.orientation
    xyz = np.array([p.x, p.y, p.z])
    xyzw = np.array([q.x, q.y, q.z, q.w])
    if not np.isfinite(xyz).all() or not np.isfinite(xyzw).all() or np.linalg.norm(xyzw) < 1e-6:
        return None
    return xyz, Rotation.from_quat(xyzw)


class EnvPerception:
    def __init__(self):
        self.lock = Lock()
        self.base_frame = rospy.get_param("~base_frame", "base")
        self.timeout = float(rospy.get_param("~pose_timeout", 0.5))
        if not np.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("pose_timeout must be finite and positive")
        self.odometry = deque(maxlen=120)
        self.objects = np.zeros((4, 8))
        self.stamps = np.full(4, -np.inf)
        self.env_obs_pub = rospy.Publisher("/env_obs", Float32MultiArray, queue_size=1)
        self.robot_pose_sub = rospy.Subscriber("/odom", Odometry, self.robot_pose_callback, queue_size=1)
        self.object_subs = [
            rospy.Subscriber(f"/object{i + 1}/pose", PoseStamped, self.object_pose_callback,
                             callback_args=i, queue_size=1)
            for i in range(4)
        ]
        rospy.Timer(rospy.Duration(0.01), self.pub_env_obs)

    def robot_pose_callback(self, msg):
        measured = measured_pose(msg.pose.pose)
        if measured is None or msg.header.stamp.to_sec() <= 0 or not msg.header.frame_id:
            return
        position, rotation = measured
        # Preserve the calibrated Livox mounting transform.
        base_lidar = Rotation.from_euler("zyx", [np.pi, -np.deg2rad(30), 0.0])
        world_base = rotation * base_lidar.inv()
        xyz = position - world_base.apply([-0.37, 0.0, 0.0])
        with self.lock:
            self.odometry.append((msg.header.stamp.to_sec(), msg.header.frame_id, xyz, world_base))

    def object_pose_callback(self, msg, index):
        measured = measured_pose(msg.pose)
        stamp = msg.header.stamp.to_sec()
        if measured is None or not msg.header.frame_id or stamp <= 0:
            return
        # A bad timestamp must not block future updates for this slot.
        if not -0.1 <= rospy.Time.now().to_sec() - stamp <= self.timeout:
            return
        xyz, rotation = measured
        with self.lock:
            if not self.odometry or stamp <= self.stamps[index]:
                return
            if msg.header.frame_id == self.base_frame:
                # Use the robot pose nearest image capture, not inference completion.
                t, _, base_xyz, world_base = min(self.odometry, key=lambda sample: abs(sample[0] - stamp))
                if abs(t - stamp) > 0.1:
                    return
                xyz = base_xyz + world_base.apply(xyz)
                rotation = world_base * rotation
            elif msg.header.frame_id != self.odometry[-1][1]:
                rospy.logwarn_throttle(2.0, "Expected object poses in base or odometry frame")
                return
            self.objects[index] = pose_row(xyz, rotation)
            self.stamps[index] = stamp

    def pub_env_obs(self, event):
        now = rospy.Time.now().to_sec()
        with self.lock:
            if not self.odometry:
                return
            stamp, _, xyz, rotation = self.odometry[-1]
            if not 0 <= now - stamp <= self.timeout:
                return
            # Keep the four last sightings for planning. The controller only
            # uses a row with a fresh detection, even if odometry keeps arriving.
            age = now - self.stamps
            fresh = (age >= 0) & (age <= self.timeout)
            data = np.concatenate((pose_row(xyz, rotation), self.objects.ravel(), fresh))
        self.env_obs_pub.publish(Float32MultiArray(data=data.tolist()))


if __name__ == "__main__":
    rospy.init_node("env_perception_auto")
    EnvPerception()
    rospy.spin()
