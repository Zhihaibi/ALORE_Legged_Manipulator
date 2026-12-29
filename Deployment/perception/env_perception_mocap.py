"""Publish the VRPN scene and per-object freshness flags for both policies."""

from threading import Lock

import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped
from scipy.spatial.transform import Rotation
from std_msgs.msg import Float32MultiArray


class EnvPerception:
    def __init__(self):
        self.timeout = float(rospy.get_param("~pose_timeout", 0.5))
        if not np.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("pose_timeout must be finite and positive")
        self.lock = Lock()
        self.poses = np.zeros((5, 8))
        self.stamps = np.full(5, -np.inf)
        self.mount = Rotation.from_euler("x", np.pi / 2)
        names = ["robotBase", "object1", "object2", "object3", "object4"]
        self.subs = [
            rospy.Subscriber(f"/vrpn_client_node/{name}/pose", PoseStamped,
                             self.pose_callback, callback_args=i, queue_size=1)
            for i, name in enumerate(names)
        ]
        self.env_obs_pub = rospy.Publisher("/env_obs", Float32MultiArray, queue_size=1)
        rospy.Timer(rospy.Duration(0.01), self.pub_env_obs)

    def pose_callback(self, msg, index):
        stamp = msg.header.stamp.to_sec()
        if stamp <= 0 or not 0 <= rospy.Time.now().to_sec() - stamp <= self.timeout:
            return
        p, q = msg.pose.position, msg.pose.orientation
        xyz = [p.x, p.y, p.z]
        xyzw = [q.x, q.y, q.z, q.w]
        if not np.isfinite(xyz + xyzw).all() or np.linalg.norm(xyzw) < 1e-6:
            return
        # Keep the planner's yaw in the VRPN frame and apply the calibrated
        # local x rotation to the full quaternion used by the policy.
        yaw = np.arctan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
        rotation = Rotation.from_quat(xyzw) * self.mount
        with self.lock:
            if stamp > self.stamps[index]:
                self.poses[index] = [*xyz, yaw, *rotation.as_quat()]
                self.stamps[index] = stamp

    def pub_env_obs(self, event):
        with self.lock:
            age = rospy.Time.now().to_sec() - self.stamps
            fresh = (age >= 0) & (age <= self.timeout)
            if not fresh[0]:
                return
            data = np.concatenate((self.poses.ravel(), fresh[1:]))
        self.env_obs_pub.publish(Float32MultiArray(data=data.tolist()))


if __name__ == "__main__":
    rospy.init_node("EnvPerception", anonymous=True)
    EnvPerception()
    rospy.spin()
