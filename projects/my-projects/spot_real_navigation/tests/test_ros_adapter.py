"""Exercise real ROS message conversion without starting a node or sending data."""
import threading
from types import SimpleNamespace
import numpy as np
import pytest
pytest.importorskip('rclpy')
from sensor_msgs.msg import CameraInfo, JointState, Image
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from spot_real.ros_io import RobotIO
from spot_real.core import JointEnergy
from test_core import configured


def test_joint_name_selection_and_missing_effort_rejected():
    obj = SimpleNamespace(cfg=configured(), energy=JointEnergy(), joint_stamp=None, joint_values=None)
    msg = JointState()
    msg.name = list(reversed(obj.cfg['energy']['joint_names']))+['arm_joint']
    msg.velocity = [2.]*12+[1000.]
    msg.effort = [3.]*12+[1000.]
    msg.header.stamp.sec = 1
    RobotIO.on_joints(obj, msg)
    msg.header.stamp.nanosec = 100000000
    RobotIO.on_joints(obj, msg)
    assert obj.energy.joules == pytest.approx(7.2)  # arm excluded
    msg.effort = []
    with pytest.raises(ValueError, match='effort'):
        RobotIO.on_joints(obj, msg)


def test_rectified_intrinsics_and_camera_frame_validation():
    obj = SimpleNamespace(cfg=configured(), info=None)
    msg = CameraInfo()
    msg.header.frame_id = 'optical'
    msg.width, msg.height = 640, 360
    msg.p = [400., 0., 320., 0., 0., 400., 180., 0., 0., 0., 1., 0.]
    RobotIO.on_info(obj, msg)
    np.testing.assert_array_equal(obj.info[2], [[400, 0, 320], [0, 400, 180], [0, 0, 1]])
    msg.header.frame_id = 'camera_link'
    with pytest.raises(ValueError, match='optical'):
        RobotIO.on_info(obj, msg)


def test_dryrun_never_publishes_even_a_zero_velocity():
    class ForbiddenPublisher:
        def publish(self, msg):
            raise AssertionError('Dry run must not touch driver command topic')
    obj = SimpleNamespace(motion=False, publisher=ForbiddenPublisher())
    RobotIO.publish_command(obj, [.4, .2])
    RobotIO.publish_command(obj, [0, 0])


def test_camera_transform_uses_exact_rgb_timestamp():
    rgb = Image(height=1, width=1, encoding='rgb8', step=3, data=[1, 2, 3])
    depth = Image(height=1, width=1, encoding='32FC1', step=4, data=[0, 0, 128, 63])
    for image in (rgb, depth):
        image.header.frame_id = 'optical'
        image.header.stamp.sec = 1795432354
        image.header.stamp.nanosec = 683428518
    timestamp_ns = 1795432354683428518

    def lookup_transform(target, source, when, timeout):
        assert when.nanoseconds == timestamp_ns
        tf = TransformStamped()
        tf.transform.rotation.w = 1.0
        return tf

    obj = SimpleNamespace(cfg=configured(), motion=False,
                          tf=SimpleNamespace(lookup_transform=lookup_transform))
    frame = RobotIO.decode_images(obj, rgb, depth)
    RobotIO.transform(obj, 'optical', frame['stamp_ns'])
