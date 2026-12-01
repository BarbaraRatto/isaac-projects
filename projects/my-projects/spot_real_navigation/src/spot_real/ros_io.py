"""ROS 2 Humble adapter. Imports confined here; offline core needs no ROS."""
from collections import deque
import threading
import time
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.time import Time
from rclpy.duration import Duration
from sensor_msgs.msg import Image, CameraInfo, JointState
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, TwistStamped
from visualization_msgs.msg import Marker
import message_filters
from tf2_ros import Buffer, TransformListener
from .core import JointEnergy, normalized_quaternion, interpolate_pose
from .images import rgb_array, depth_array


def stamp_s(header):
    return header.stamp.sec+header.stamp.nanosec*1e-9


def xyz(v):
    return np.array([v.x, v.y, v.z], dtype=float)


def wxyz(q):
    return normalized_quaternion([q.w, q.x, q.y, q.z])


class RobotIO(Node):
    def __init__(self, cfg, gate, motion, command_log=None, *, zed_test=False,
                 on_camera_message=None, image_queue_depth=2):
        super().__init__('spot_real_navigation')
        self.cfg, self.gate, self.motion, self.command_log = cfg, gate, motion, command_log
        self.lock = threading.RLock()
        self.errors = {}
        self.odom = deque(maxlen=100)
        self.frame = None
        self.info = None
        self.joint_stamp = None
        self.joint_values = None
        self.last_motion = np.zeros(2)
        self.energy = JointEnergy(cfg['energy']['max_joint_gap_s'])
        reliable = cfg['ros']['sensor_reliability'] == 'reliable'
        qos = QoSProfile(depth=2, reliability=(ReliabilityPolicy.RELIABLE if reliable
                         else ReliabilityPolicy.BEST_EFFORT), durability=DurabilityPolicy.VOLATILE)
        topics = cfg['ros']['topics']
        if not zed_test:
            self.create_subscription(Odometry, topics['odom'], lambda m: self.guarded('odom', self.on_odom, m), qos)
            self.create_subscription(JointState, topics['joints'], lambda m: self.guarded('joints', self.on_joints, m), qos)
        self.create_subscription(CameraInfo, topics['camera_info'], lambda m: self.guarded('info', self.on_info, m), qos)
        image_group = MutuallyExclusiveCallbackGroup()
        image_qos = QoSProfile(depth=image_queue_depth, reliability=qos.reliability,
                               durability=qos.durability)
        self.rgb_sub = message_filters.Subscriber(self, Image, topics['rgb'], qos_profile=image_qos,
                                                  callback_group=image_group)
        self.depth_sub = message_filters.Subscriber(self, Image, topics['depth'], qos_profile=image_qos,
                                                    callback_group=image_group)
        if on_camera_message is not None:
            self.rgb_sub.registerCallback(lambda msg: on_camera_message('rgb', msg))
            self.depth_sub.registerCallback(lambda msg: on_camera_message('depth', msg))
        self.sync = message_filters.ApproximateTimeSynchronizer([self.rgb_sub, self.depth_sub], 5,
                                                               cfg['camera']['sync_slop_s'])
        self.sync.registerCallback(self.on_images)
        if not zed_test:
            self.tf = Buffer(cache_time=Duration(seconds=10.))
            self.listener = TransformListener(self.tf, self)
        self.command_class = TwistStamped if cfg['ros']['command_type'].endswith('TwistStamped') else Twist
        # No driver command publisher at all in dry-run.
        self.publisher = self.create_publisher(self.command_class, topics['command'], 1) if motion else None
        self.marker_pub = self.create_publisher(Marker, '/spot_real/goal_marker', 1)
        self.goal_marker = None

    def now_s(self):
        return self.get_clock().now().nanoseconds*1e-9

    def guarded(self, key, fn, *args):
        try:
            with self.lock:
                fn(*args)
                self.errors.pop(key, None)
        except Exception as exc:
            self.record_error(key, exc)

    def record_error(self, key, exc):
        with self.lock:
            self.errors[key] = str(exc)
        self.gate.stop()

    def on_odom(self, msg):
        frames = self.cfg['ros']['frames']
        if msg.header.frame_id != frames['odom'] or msg.child_frame_id != frames['body']:
            raise ValueError('Odometry frame/child mismatch: require configured odom -> body')
        stamp = stamp_s(msg.header)
        if self.odom and stamp <= self.odom[-1][0]:
            return  # Scarta il campione fuori ordine o duplicato.
        p, q = xyz(msg.pose.pose.position), wxyz(msg.pose.pose.orientation)
        linear, angular = xyz(msg.twist.twist.linear), xyz(msg.twist.twist.angular)
        if not np.isfinite(np.concatenate((p, linear, angular))).all():
            raise ValueError('Non-finite odometry')
        self.odom.append((stamp, p, q, linear, angular))

    def on_joints(self, msg):
        names = self.cfg['energy']['joint_names']
        if len(set(msg.name)) != len(msg.name):
            raise ValueError('Duplicate joint names')
        indices = [list(msg.name).index(name) for name in names]
        if len(msg.velocity) != len(msg.name) or len(msg.effort) != len(msg.name):
            raise ValueError('JointState must include measured velocity and effort for each joint')
        stamp = stamp_s(msg.header)
        self.energy.update(stamp, np.asarray(msg.velocity)[indices],
                           np.asarray(msg.effort)[indices]*self.cfg['energy']['effort_scale_nm'])
        self.joint_stamp = stamp
        self.joint_values = dict(names=names, velocity_rad_s=np.asarray(msg.velocity)[indices].tolist(),
                                effort_nm=(np.asarray(msg.effort)[indices]*self.cfg['energy']['effort_scale_nm']).tolist())

    def on_info(self, msg):
        if msg.header.frame_id != self.cfg['ros']['frames']['camera_optical']:
            raise ValueError('CameraInfo frame must match the configured optical frame')
        if self.cfg['camera']['intrinsics'] == 'P':
            projection = np.asarray(msg.p).reshape(3, 4)
            if not np.allclose(projection[:, 3], 0, atol=1e-7):
                raise ValueError('Use rectified LEFT/RGB camera calibration (P must have zero translation)')
            k = projection[:, :3]
        else:
            k = np.asarray(msg.k).reshape(3, 3)
        if k[0, 0] <= 0 or k[1, 1] <= 0 or not np.isfinite(k).all():
            raise ValueError('Invalid intrinsics')
        if msg.roi.do_rectify or msg.roi.x_offset or msg.roi.y_offset or msg.binning_x > 1 or msg.binning_y > 1:
            raise ValueError('ROI/binning needs adjusted intrinsics: publish matching full rectified CameraInfo')
        self.info = (msg.width, msg.height, k.copy())

    def on_images(self, rgb, depth):
        try:
            # Convert images while odometry and joint callbacks can update the snapshot.
            frame = self.decode_images(rgb, depth)
            with self.lock:
                if self.frame is not None and frame['stamp'] <= self.frame['stamp']:
                    raise ValueError('Non-increasing image timestamps')
                self.frame = frame
                self.errors.pop('images', None)
        except Exception as exc:
            self.record_error('images', exc)

    def decode_images(self, rgb, depth):
        frame_id = self.cfg['ros']['frames']['camera_optical']
        if rgb.header.frame_id != frame_id or depth.header.frame_id != frame_id:
            raise ValueError('RGB and aligned depth must share the configured optical frame')
        if depth.encoding not in ('32FC1', '16UC1'):
            raise ValueError('Supported depth encodings: 32FC1 metres / 16UC1 with explicit scale')
        color = rgb_array(rgb)
        z = depth_array(depth, self.cfg['camera']['uint16_depth_scale_m'])
        if color.shape[:2] != z.shape:
            raise ValueError('RGB/depth resolution mismatch; use registered depth')
        z[~np.isfinite(z) | (z <= 0)] = np.nan
        if np.mean(~np.isfinite(z)) > self.cfg['camera']['max_invalid_fraction']:
            raise ValueError('Too few valid depth pixels')
        stamp = rgb.header.stamp
        return dict(stamp=stamp_s(rgb.header), stamp_ns=stamp.sec*10**9 + stamp.nanosec,
                    depth_stamp=stamp_s(depth.header), rgb=color, depth=z)

    def fresh(self, stamp, limit):
        age = self.now_s()-stamp
        if stamp <= 0 or age < -.05 or age > limit:
            raise ValueError(f'Stale/mismatched clock: age={age:.3f}s (limit {limit}s)')
        return max(0., age)

    def snapshot(self):
        with self.lock:
            if self.errors:
                raise ValueError(str(self.errors))
            if not self.odom or self.joint_stamp is None or self.frame is None or self.info is None:
                raise ValueError('Waiting for odom, joints, synchronized RGB/depth and CameraInfo')
            timing = self.cfg['timing']
            odom = self.odom[-1]
            sensor_limit = timing['max_sensor_age_s']
            image_limit = timing.get('max_image_age_s', sensor_limit)
            odom_age = self.fresh(odom[0], sensor_limit)
            image_age = max(self.fresh(self.frame['stamp'], image_limit),
                            self.fresh(self.frame['depth_stamp'], image_limit))
            joint_age = self.fresh(self.joint_stamp, timing['max_joint_age_s'])
            if (self.info[0], self.info[1]) != (self.frame['rgb'].shape[1], self.frame['rgb'].shape[0]):
                raise ValueError('CameraInfo resolution differs from RGB/depth')
            return dict(odom=odom, frame=self.frame, intrinsic=self.info[2], energy=self.energy.joules,
                        joint_values=self.joint_values,
                        joint_stamp=self.joint_stamp, input_deadline=time.monotonic()+min(
                            sensor_limit-odom_age, image_limit-image_age,
                            timing['max_joint_age_s']-joint_age))

    def capture_pose(self, stamp):
        until = time.monotonic()+.1
        while True:
            time.sleep(.005)
            with self.lock:
                samples = list(self.odom)
            for a, b in zip(samples, samples[1:]):
                if a[0] <= stamp <= b[0]:
                    if b[0]-a[0] > self.cfg['timing']['pose_bracket_max_s']:
                        raise ValueError('Odometry gap at image acquisition'f'a_stamp={a[0]}, b_stamp={b[0]}, image_stamp={stamp}')
                    return interpolate_pose(a, b, stamp)
            if time.monotonic() >= until:
                break
            time.sleep(.005)
        raise ValueError('No bracketing odometry for this image yet; check clocks and frequencies.'
    f'a_stamp={a[0]}, b_stamp={b[0]}, image_stamp={stamp}')

    def transform(self, source, stamp_ns):
        target = self.cfg['ros']['frames']['odom']
        # During diagnostics, allow the matching TF to arrive after the image.
        wait_s = .03 if self.motion else .10
        transform = self.tf.lookup_transform(target, source,
                    Time(nanoseconds=stamp_ns), timeout=Duration(seconds=wait_s))
        return xyz(transform.transform.translation), wxyz(transform.transform.rotation)

    def set_goal_marker(self, goal, z):
        marker = Marker()
        marker.header.frame_id = self.cfg['ros']['frames']['odom']
        marker.ns, marker.id, marker.type, marker.action = 'goal', 0, Marker.SPHERE, Marker.ADD
        marker.pose.position.x, marker.pose.position.y = map(float, goal)
        marker.pose.position.z = float(z)
        marker.pose.orientation.w = 1.
        marker.scale.x = marker.scale.y = marker.scale.z = .25
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = 1., .2, .1, 1.
        self.goal_marker = marker

    def publish_command(self, command):
        if not self.motion:
            return
        msg = self.command_class()
        twist = msg.twist if self.command_class is TwistStamped else msg
        if self.command_class is TwistStamped:
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.cfg['ros']['frames']['body']
        twist.linear.x, twist.angular.z = map(float, command)
        self.publisher.publish(msg)
        self.last_motion = np.asarray(command).copy()
        if self.command_log is not None:
            self.command_log(self.now_s(), command)

    def publish_loop(self, stop_event):
        while not stop_event.wait(1./self.cfg['timing']['publish_hz']):
            try:
                # Re-check live data independently of policy inference.
                self.snapshot()
                command = self.gate.current()
            except Exception:
                command = np.zeros(2)
            self.publish_command(command)
            if self.goal_marker is not None:
                self.goal_marker.header.stamp = self.get_clock().now().to_msg()
                self.marker_pub.publish(self.goal_marker)
        if self.motion:
            for _ in range(3):
                self.publish_command(np.zeros(2))
                time.sleep(.03)
