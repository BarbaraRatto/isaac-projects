#!/usr/bin/env python3
"""Run the real policy with live ZED images and a synthetic stationary robot.

Run with the ZED driver alone:
    python3 test_policy_zed.py --profile test13 --goal-forward 1 --device cuda:0

Inspect camera_timing.csv and camera_summary.json in the printed results folder.
The test uses the production synchronizer and stops on the first missed pair,
just like the normal dry run. Arrival rates describe the observed test window.
"""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
from geometry_msgs.msg import Twist

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from spot_real.runner import main
from spot_real.ros_io import RobotIO


class ZedPolicyIO(RobotIO):
    def __init__(self, cfg, gate, run, image_queue_depth=2):
        self.run = run
        self.camera_events = []
        self.base_position = np.array([0., 0., .55])
        self.base_orientation = np.array([1., 0., 0., 0.])
        self.camera_position = np.array([.25, 0., .75])
        self.camera_orientation = np.array([.5, -.5, .5, -.5])
        self.zero_velocity = np.zeros(3)
        self.joint_values_fixture = dict(
            names=cfg['energy']['joint_names'],
            velocity_rad_s=[0.] * 12,
            effort_nm=[0.] * 12,
        )
        super().__init__(cfg, gate, motion=False, zed_test=True,
                         on_camera_message=self.record_image, image_queue_depth=image_queue_depth)
        self.proposal_publisher = self.create_publisher(Twist, '/zed_test/cmd_vel', 1)
        print('Velocity proposals: /zed_test/cmd_vel', flush=True)

    def publish_proposal(self, command):
        message = Twist()
        message.linear.x = float(command[0])
        message.angular.z = float(command[1])
        self.proposal_publisher.publish(message)

    def record_image(self, stream, message):
        stamp = message.header.stamp
        self.record_event(stream, stamp.sec * 10**9 + stamp.nanosec)

    def record_event(self, stream, stamp_ns, depth_stamp_ns=None):
        arrival_ns = time.monotonic_ns()
        age_ms = (self.get_clock().now().nanoseconds - stamp_ns) / 1e6
        self.camera_events.append((stream, arrival_ns, stamp_ns, age_ms, depth_stamp_ns))

    def on_info(self, msg):
        self.record_image('camera_info', msg)
        super().on_info(msg)

    def on_images(self, rgb, depth):
        super().on_images(rgb, depth)
        rgb_stamp, depth_stamp = rgb.header.stamp, depth.header.stamp
        with self.lock:
            accepted = 'images' not in self.errors
        if accepted:
            self.record_event('accepted_pair', rgb_stamp.sec * 10**9 + rgb_stamp.nanosec,
                              depth_stamp.sec * 10**9 + depth_stamp.nanosec)

    def snapshot(self):
        with self.lock:
            if not self.errors and (self.frame is None or self.info is None):
                missing = []
                if self.frame is None:
                    missing.append('synchronized RGB/depth')
                if self.info is None:
                    missing.append('CameraInfo')
                raise ValueError('Waiting for ZED: ' + ', '.join(missing))
            stamp = self.now_s()
            self.odom.append((stamp, self.base_position, self.base_orientation,
                              self.zero_velocity, self.zero_velocity))
            self.joint_stamp = stamp
            self.joint_values = self.joint_values_fixture
            return super().snapshot()

    def capture_pose(self, stamp):
        return self.base_position, self.base_orientation

    def transform(self, source, stamp_ns):
        if source != self.cfg['ros']['frames']['camera_optical']:
            raise ValueError(f'No synthetic transform defined for {source}')
        return self.camera_position, self.camera_orientation

    def set_goal_marker(self, goal, z):
        pass

    def destroy_node(self):
        try:
            self.write_camera_report()
        finally:
            super().destroy_node()

    def write_camera_report(self):
        events = sorted(self.camera_events, key=lambda event: event[1])
        with (self.run / 'camera_timing.csv').open('w', newline='') as output:
            writer = csv.writer(output)
            writer.writerow(['stream', 'arrival_monotonic_ns', 'header_stamp_ns',
                             'age_ms', 'paired_depth_stamp_ns'])
            writer.writerows(events)

        tick_ms = 1000 / self.cfg['timing']['control_hz']
        report = {'expected_zed_hz': 15, 'policy_period_ms': tick_ms, 'streams': {}}
        for stream in ('rgb', 'depth', 'camera_info', 'accepted_pair', 'policy_tick'):
            samples = [event for event in events if event[0] == stream]
            gaps = np.diff([event[1] for event in samples]) / 1e6
            ages = [event[3] for event in samples]
            stats = dict(count=len(samples), hz=None, max_gap_ms=None,
                         max_age_ms=max(ages, default=None),
                         gaps_over_policy_period=int(np.count_nonzero(gaps > tick_ms)))
            if gaps.size:
                stats.update(hz=round(1000 / float(gaps.mean()), 2),
                             max_gap_ms=round(float(gaps.max()), 2))
            if stream == 'accepted_pair':
                stats['max_rgb_depth_skew_ms'] = max(
                    (abs(event[2] - event[4]) / 1e6 for event in samples), default=None)
            report['streams'][stream] = stats
            print(f'CAMERA {stream}: {stats}', flush=True)
        (self.run / 'camera_summary.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    raise SystemExit(main(zed_test_factory=ZedPolicyIO))
