#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from nav_msgs.msg import Odometry
from cv_bridge import CvBridge
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

class ArucoLocalizationNode(Node):
    def __init__(self):
        super().__init__('aruco_localization_node')
       
        self.bridge = CvBridge()
        self.camera_matrix = None
        self.dist_coeffs = None
       
        self.marker_size = 0.4
       
        try:
            self.aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_1000)
            self.aruco_params = cv2.aruco.DetectorParameters_create()
        except AttributeError:
            self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
            self.aruco_params = cv2.aruco.DetectorParameters()
       
        self.known_markers = {
            0: self.create_transform_matrix([-2.99, 2.0, 1.0], [1.5708, 0.0, -1.5708]),
            1: self.create_transform_matrix([2.99, 2.0, 1.0], [1.5708, 0.0, -1.5708]),
            2: self.create_transform_matrix([0.0, -4.24, 1.0], [0.0, -3.1415, -1.5708]),
            3: self.create_transform_matrix([1.39, -3.75, 0.3], [1.5708, 0.0, -1.5708]),
            4: self.create_transform_matrix([-1.4, -0.81, 0.3], [0.0, 0.0, -1.5708]),
            5: self.create_transform_matrix([-1.4, 0.81, 0.3], [0.0, -3.1415, -1.5708])
        }
       
        self.T_robot_camera = self.create_transform_matrix([0.08, 0.0, 0.255], [0.0, 0.0, 0.0])
        self.T_camera_robot = np.linalg.inv(self.T_robot_camera)
       
        self.info_sub = self.create_subscription(
            CameraInfo, '/camera/camera_info', self.info_callback, 10
        )
        self.image_sub = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 10
        )
        self.odom_pub = self.create_publisher(Odometry, '/aruco/odometry', 10)
       
        self.get_logger().info('ArUco localization node started and waiting for frames.')

    def info_callback(self, msg):
        if self.camera_matrix is None:
            self.camera_matrix = np.array(msg.k).reshape(3, 3)
            self.dist_coeffs = np.array(msg.d)
            self.get_logger().info('Calibrated camera intrinsic matrix successfully obtained!')

    def image_callback(self, msg):
        if self.camera_matrix is None:
            return
           
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
       
        corners, ids, _ = cv2.aruco.detectMarkers(
            cv_image, self.aruco_dict, parameters=self.aruco_params
        )
       
        if ids is not None:
            self.get_logger().info(f'---> MARKED DETECTED ON CAMERA! ID: {ids.flatten()}')
           
            rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                corners, self.marker_size, self.camera_matrix, self.dist_coeffs
            )
           
            for i, marker_id in enumerate(ids.flatten()):
                if marker_id in self.known_markers:
                    rmat, _ = cv2.Rodrigues(rvecs[i])
                    T_camera_marker = np.eye(4)
                    T_camera_marker[:3, :3] = rmat
                    T_camera_marker[:3, 3] = tvecs[i]
                   
                    T_marker_camera = np.linalg.inv(T_camera_marker)
                   
                    T_world_marker = self.known_markers[marker_id]
                    T_world_robot = T_world_marker @ T_marker_camera @ self.T_camera_robot
                   
                    distancia = np.linalg.norm(tvecs[i])
                   
                    self.publish_odometry(T_world_robot, msg.header.stamp, distancia)
                    self.get_logger().info(f'---> Odometry sent to the EKF! Tag distance: {distancia:.2f}m')
                    break
                else:
                    self.get_logger().warning(f'CAUTION: ID {marker_id} was read, but does not exist in dictionary self.known_markers!')

    def create_transform_matrix(self, trans, euler_xyz):
        mat = np.eye(4)
        mat[:3, :3] = R.from_euler('xyz', euler_xyz).as_matrix()
        mat[:3, 3] = trans
        return mat

    def publish_odometry(self, T_world_robot, stamp, distancia):
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = 'map'
        odom.child_frame_id = 'base_link'
       
        odom.pose.pose.position.x = float(T_world_robot[0, 3])
        odom.pose.pose.position.y = float(T_world_robot[1, 3])
        odom.pose.pose.position.z = float(T_world_robot[2, 3])
       
        quat = R.from_matrix(T_world_robot[:3, :3]).as_quat()
        odom.pose.pose.orientation.x = float(quat[0])
        odom.pose.pose.orientation.y = float(quat[1])
        odom.pose.pose.orientation.z = float(quat[2])
        odom.pose.pose.orientation.w = float(quat[3])
       
        var_pos = 0.01 * (distancia ** 2)
        var_ang = 0.05 * (distancia ** 2)
       
        covariance = np.diag([var_pos, var_pos, var_pos, var_ang, var_ang, var_ang]).flatten().tolist()
        odom.pose.covariance = covariance
       
        self.odom_pub.publish(odom)

def main(args=None):
    rclpy.init(args=args)
    node = ArucoLocalizationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

