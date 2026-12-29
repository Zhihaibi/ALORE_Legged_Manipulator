#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import rospy
import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import Bool, Float32MultiArray
import numpy as np
from pupil_apriltags import Detector

bridge = CvBridge()
camera_matrix = None
dist_coeffs = None
start_detect = False   

detector = Detector(families='tagStandard41h12')
TAG_SIZE = 0.057  # m

result_pub = None
object_publishers = {}


def transform(values):
    """Rigid transform encoded as xyz, qx, qy, qz, qw."""
    pose = np.asarray(values, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("Expected a finite xyz + xyzw calibration")
    return pose[:3], Rotation.from_quat(pose[3:])


def configure_objects():
    # A tag ID denotes one particular object, independent of detection order.
    ids = rospy.get_param("~tag_ids", [])
    if not ids:
        return
    if (not isinstance(ids, list) or len(ids) > 4 or
            any(type(tag) is not int or tag < 0 for tag in ids) or len(set(ids)) != len(ids)):
        raise ValueError("Expected at most four unique non-negative integer tag IDs")
    camera = transform(rospy.get_param("~camera_in_base"))
    offsets = rospy.get_param("~object_in_tag", {})
    if not isinstance(offsets, dict):
        raise ValueError("Expected object_in_tag keyed by tag ID")
    frame = rospy.get_param("~base_frame", "base")
    for slot, tag in enumerate(ids, start=1):
        offset = transform(offsets.get(str(tag), [0, 0, 0, 0, 0, 0, 1]))
        pub = rospy.Publisher(f"/object{slot}/pose", PoseStamped, queue_size=1)
        object_publishers[tag] = (pub, frame, camera, offset)


def publish_object(det, stamp):
    pub, frame, (camera_xyz, base_camera), (offset, tag_object) = object_publishers[det.tag_id]
    xyz = det.pose_t.flatten()
    if not np.isfinite(xyz).all() or xyz[2] <= 0 or not np.isfinite(det.pose_R).all():
        return
    camera_tag = Rotation.from_matrix(det.pose_R)
    position = camera_xyz + base_camera.apply(xyz + camera_tag.apply(offset))
    orientation = (base_camera * camera_tag * tag_object).as_quat()
    msg = PoseStamped()
    msg.header.stamp, msg.header.frame_id = stamp, frame
    p, q = msg.pose.position, msg.pose.orientation
    p.x, p.y, p.z = position.tolist()
    q.x, q.y, q.z, q.w = orientation.tolist()
    pub.publish(msg)


def cam_info_cb(msg):
    global camera_matrix, dist_coeffs
    camera_matrix = np.array(msg.K).reshape(3, 3)
    dist_coeffs = np.array(msg.D)

def trigger_cb(msg: Bool):
    global start_detect
    if msg.data:
        rospy.loginfo("Received detect trigger!")
        start_detect = True

def image_cb(img_msg):
    global start_detect, camera_matrix

    if not start_detect and not object_publishers:
        return

    if camera_matrix is None:
        return

    img = bridge.imgmsg_to_cv2(img_msg, "bgr8")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    detections = detector.detect(
        gray,
        estimate_tag_pose=True,
        camera_params=(camera_matrix[0,0], camera_matrix[1,1],
                       camera_matrix[0,2], camera_matrix[1,2]),
        tag_size=TAG_SIZE
    )

    for detection in detections:
        if detection.tag_id in object_publishers:
            publish_object(detection, img_msg.header.stamp)
    # Retain the existing triggered four-value topic for legacy consumers.
    if not start_detect:
        return
    if len(detections) == 0:
        rospy.logwarn("Tag NOT detected! No result published.")
        start_detect = False
        return

    det = detections[0]
    R = det.pose_R
    t = det.pose_t.flatten()


    sy = np.sqrt(R[0,0] * R[0,0] + R[1,0] * R[1,0])
    singular = sy < 1e-6

    if not singular:
        roll = np.arctan2(R[2,1], R[2,2])
    else:
        roll = np.arctan2(-R[1,2], R[1,1])

    roll_deg = np.degrees(roll)


    msg = Float32MultiArray()
    msg.data = [float(t[0]), float(t[1]), float(t[2]), float(roll)]
    result_pub.publish(msg)

    rospy.loginfo("Result Published -> x=%.3f y=%.3f z=%.3f roll=%.2f°"
                  % (t[0], t[1], t[2], roll))

    start_detect = False 

if __name__ == '__main__':
    rospy.init_node("apriltag_trigger_detect")

    TAG_SIZE = float(rospy.get_param("~tag_size", TAG_SIZE))
    if not np.isfinite(TAG_SIZE) or TAG_SIZE <= 0:
        raise ValueError("tag_size must be positive and in meters")
    configure_objects()
    result_pub = rospy.Publisher("/apriltag_pose_result", Float32MultiArray, queue_size=1)
    rospy.Subscriber("/apriltag_start_detect", Bool, trigger_cb)
    rospy.Subscriber("/camera/color/image_raw", Image, image_cb, queue_size=1, buff_size=2**24)
    rospy.Subscriber("/camera/color/camera_info", CameraInfo, cam_info_cb)

    if object_publishers:
        rospy.loginfo("Publishing object poses for tag IDs %s", list(object_publishers))
    else:
        rospy.loginfo("No ~tag_ids configured. Waiting for /apriltag_start_detect.")
    rospy.spin()
