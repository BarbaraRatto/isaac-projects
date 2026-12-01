import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import threading
import time
import traceback
import numpy as np
from .settings import ROOT, load_yaml, load_profile, validate_config
from .core import (CommandGate, resolve_goal, yaw_of, observation, physical_command,
                   normalized_command)
from .perception import quaternion_matrix


def parser():
    p = argparse.ArgumentParser(description='Real Spot navigation: dry-run unless --enable-motion')
    p.add_argument('--profile', choices=('test12', 'test13'), default='test12')
    p.add_argument('--config', type=Path, default=ROOT/'config/hardware.yaml')
    p.add_argument('--goal-forward', type=float, help='metres forward in initial yaw frame')
    p.add_argument('--goal-left', type=float, help='metres left in initial yaw frame')
    p.add_argument('--goal-odom', type=float, nargs=2, metavar=('X', 'Y'))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--enable-motion', action='store_true')
    p.add_argument('--check-inputs', action='store_true', help='Read-only ROS/TF check, no DINO or commands')
    p.add_argument('--seconds', type=float, default=10., help='duration of --check-inputs')
    p.add_argument('--duration-s', type=float, help='Set the dry-run time limit in seconds')
    p.add_argument('--save-rgbd', action='store_true', help='Save input RGBD frames (disk-intensive)')
    p.add_argument('--reuse-last-frame', action='store_true',
                   help='Reuse the last valid visual state when a ZED pair repeats, within the image age limit')
    p.add_argument('--results-dir', type=Path, default=ROOT/'results')
    return p


def main(argv=None, *, zed_test_factory=None):
    p = parser()
    if zed_test_factory is not None:
        p.add_argument('--image-queue-depth', type=int, default=2, help='ROS subscriber queue depth for RGB and depth')
    args = p.parse_args(argv)
    if zed_test_factory is not None and args.image_queue_depth < 1:
        p.error('--image-queue-depth must be positive')
    if zed_test_factory is not None and args.enable_motion:
        p.error('The ZED-only test is always read-only')
    if args.duration_s is not None:
        if not math.isfinite(args.duration_s) or args.duration_s <= 0:
            p.error('--duration-s must be finite and positive')
        if args.check_inputs:
            p.error('Use --seconds for --check-inputs')
        if args.enable_motion:
            p.error('--duration-s applies to dry runs')
    relative = None
    if args.check_inputs:
        if args.enable_motion:
            p.error('--check-inputs is always read-only')
        if args.reuse_last_frame:
            p.error('--reuse-last-frame applies to policy runs')
        if not args.seconds > 0:
            p.error('--seconds must be positive')
    else:
        relative_set = args.goal_forward is not None or args.goal_left is not None
        if relative_set == (args.goal_odom is not None):
            p.error('Choose --goal-forward F --goal-left L OR --goal-odom X Y')
        if relative_set:
            relative = [args.goal_forward or 0., args.goal_left or 0.]
        if not np.isfinite(relative if relative is not None else args.goal_odom).all():
            p.error('Goal must be finite')
    cfg = load_yaml(args.config)
    try:
        validate_config(cfg, motion=args.enable_motion)
        profile, model_dir, manifest = load_profile(args.profile)
    except Exception as exc:
        p.error(str(exc))
    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    from .ros_io import RobotIO
    run = args.results_dir/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+args.profile+
                            ('_zed_only' if zed_test_factory is not None else
                             '_inputs' if args.check_inputs else '_motion' if args.enable_motion else '_dryrun'))
    run.mkdir(parents=True, exist_ok=False)
    (run/'config.json').write_text(json.dumps(dict(arguments={k: str(v) if isinstance(v, Path) else v
                             for k, v in vars(args).items()}, hardware=cfg, profile=profile,
                             model_manifest=manifest), indent=2)+'\n')
    status = {'outcome': 'starting', 'motion_enabled': args.enable_motion,
              'energy_definition': 'sum(abs(joint torque Nm * joint speed rad/s)), integrated by timestamps',
              'profile': args.profile, 'reused_frame_ticks': 0}
    if zed_test_factory is not None:
        status['synthetic_robot_inputs'] = True
    observation_rows, action_rows, observation_times = [], [], []
    error_log = (run/'errors.log').open('w')
    trajectory = (run/'trajectory.csv').open('w', newline='', buffering=1)
    path_writer = csv.writer(trajectory)
    path_writer.writerow(['elapsed_s', 'ros_time_s', 'x_m', 'y_m', 'z_m', 'yaw_rad', 'goal_x_m', 'goal_y_m',
                         'distance_m', 'linear_x_m_s', 'linear_y_m_s', 'angular_z_rad_s',
                         'requested_vx_m_s', 'requested_wz_rad_s', 'limited_vx_m_s', 'limited_wz_rad_s',
                         'published_vx_m_s', 'published_wz_rad_s', 'energy_j', 'power_ema_w',
                         'visual_valid', 'geometry_valid', 'inference_s', 'phase'])
    commands_file = (run/'commands.csv').open('w', newline='', buffering=1)
    commands = csv.writer(commands_file)
    commands.writerow(['ros_time_s', 'vx_m_s', 'wz_rad_s'])
    gate = CommandGate(cfg['timing']['command_ttl_s'])
    stopped = threading.Event()
    rclpy.init(args=[])
    if zed_test_factory is None:
        node = RobotIO(cfg, gate, args.enable_motion, lambda t, c: commands.writerow([t, *c]))
    else:
        node = zed_test_factory(cfg, gate, run, args.image_queue_depth)
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    publisher_thread = threading.Thread(target=node.publish_loop, args=(stopped,), daemon=True)
    spin_thread.start()
    publisher_thread.start()
    print(f'RESULTS: {run}\nMODE: {"MOTION ENABLED" if args.enable_motion else "READ ONLY; no velocity publisher"}', flush=True)
    start_wall = time.monotonic()
    last_status = 0.
    try:
        actor = vision = None
        if not args.check_inputs:
            import torch
            from .policy import Actor
            from .vision import Vision
            torch.set_num_threads(2)
            actor = Actor.load(model_dir/'actor.pt', args.device)
            vision = Vision(ROOT/'models/dinov2', model_dir/'pca32.npz', args.device)
            # Model initialization and kernels are warmed before any nonzero command.
            vision.features(np.zeros((360, 640, 3), dtype=np.uint8))
            actor.action(np.zeros(3255, dtype=np.float32))
        waiting_since = time.monotonic()
        while True:
            try:
                snap = node.snapshot()
                capture_pos, _ = node.capture_pose(snap['frame']['stamp'])
                node.transform(cfg['ros']['frames']['camera_optical'], snap['frame']['stamp_ns'])
                for frame in cfg['camera']['self_filter_frames']:
                    node.transform(frame, snap['frame']['stamp_ns'])
                break
            except Exception as exc:
                if time.monotonic()-waiting_since > cfg['timing']['startup_timeout_s']:
                    raise RuntimeError(f'Inputs/TF not ready: {exc}') from exc
                if time.monotonic()-last_status > 2:
                    print(f'WAITING: {exc}', flush=True)
                    last_status = time.monotonic()
                time.sleep(.1)
        if args.check_inputs:
            checks_started = time.monotonic()
            while time.monotonic()-checks_started < args.seconds:
                snap = node.snapshot()
                node.capture_pose(snap['frame']['stamp'])
                node.transform(cfg['ros']['frames']['camera_optical'], snap['frame']['stamp_ns'])
                if time.monotonic()-last_status > 1:
                    print(f'INPUTS OK: x,y={snap["odom"][1][:2]}, joint energy={snap["energy"]:.1f} J, '
                          f'RGB={snap["frame"]["rgb"].shape}, valid depth=' 
                          f'{np.isfinite(snap["frame"]["depth"]).mean():.1%}', flush=True)
                    last_status = time.monotonic()
                time.sleep(.1)
            import cv2
            capture_pos, capture_q = node.capture_pose(snap['frame']['stamp'])
            camera_pos, camera_q = node.transform(cfg['ros']['frames']['camera_optical'], snap['frame']['stamp_ns'])
            cv2.imwrite(str(run/'rgb.png'), cv2.cvtColor(snap['frame']['rgb'], cv2.COLOR_RGB2BGR))
            np.savez_compressed(run/'rgbd.npz', rgb=snap['frame']['rgb'], depth=snap['frame']['depth'],
                                intrinsic=snap['intrinsic'], base_position=capture_pos, base_q_wxyz=capture_q,
                                camera_position=camera_pos, camera_q_wxyz=camera_q)
            (run/'input_values.json').write_text(json.dumps(dict(joints=snap['joint_values'],
                            base_position=capture_pos.tolist(), base_q_wxyz=capture_q.tolist(),
                            camera_position=camera_pos.tolist(), camera_q_wxyz=camera_q.tolist()), indent=2)+'\n')
            status.update(outcome='inputs_passed', note='Verifies data flow, not physical correctness of calibration/torques')
        else:
            goal = resolve_goal(snap['odom'][1], yaw_of(snap['odom'][2]), relative=relative, odom=args.goal_odom)
            start_position = snap['odom'][1].copy()
            distance = float(np.linalg.norm(goal-start_position[:2]))
            deadline = args.duration_s if args.duration_s is not None else float(np.clip(15+4*distance, 60, 90))
            status.update(goal_odom=goal.tolist(), start_odom=start_position.tolist(), deadline_s=deadline)
            node.set_goal_marker(goal, start_position[2]-.35)
            print(f'FIXED GOAL odom={goal.tolist()}, initial distance={distance:.2f} m, deadline={deadline:.0f} s', flush=True)
            origin = time.monotonic()
            baseline_energy = last_energy = snap['energy']
            power_ema = 0.
            previous = np.zeros(2, dtype=np.float32)  # training reset state
            ticks = 0
            last_frame = None
            last_position = start_position
            last_power_time = origin
            stable, aligned = 0, False
            path_length = 0.
            frames_dir = run/'frames'
            if args.save_rgbd:
                frames_dir.mkdir()
            while True:
                tick = time.monotonic()
                elapsed = tick-origin
                snap = node.snapshot()
                odom = snap['odom']
                position, q = odom[1:3]
                distance = float(np.linalg.norm(goal-position[:2]))
                if distance <= .55 or elapsed >= deadline:
                    gate.stop()
                    reached = distance <= .55
                    status['outcome'] = (('goal' if reached else 'timeout') if args.enable_motion
                                         else ('goal_observed_dryrun' if reached else 'dryrun_finished'))
                    path_length += float(np.linalg.norm(position[:2]-last_position[:2]))
                    last_energy = snap['energy']
                    linear, angular = odom[3:]
                    cells = vision.query(position, yaw_of(q), node.now_s())
                    path_writer.writerow([elapsed, odom[0], *position, yaw_of(q), *goal, distance,
                                          linear[0], linear[1], angular[2], 0, 0, 0, 0,
                                          *node.last_motion, snap['energy']-baseline_energy, power_ema,
                                          cells[:, 36].sum(), cells[:, 37].sum(), 0, 'finished'])
                    break
                rotation = quaternion_matrix(q)
                tilt = math.degrees(math.acos(np.clip(rotation[2, 2], -1, 1)))
                if tilt > cfg['safety']['max_tilt_deg']:
                    raise RuntimeError(f'Tilt guard: {tilt:.1f} degrees')
                if np.linalg.norm(position-last_position) > cfg['safety']['max_pose_jump_m']:
                    raise RuntimeError('Odometry discontinuity: restart the mission after checking localization')
                frame = snap['frame']
                if zed_test_factory is not None:
                    node.record_event('policy_tick', frame['stamp_ns'])
                if frame['stamp_ns'] == last_frame:
                    if not args.reuse_last_frame:
                        raise RuntimeError('No new camera frame at the navigation tick; check camera rate')
                    status['reused_frame_ticks'] += 1
                    if zed_test_factory is not None:
                        node.record_event('reused_pair_tick', frame['stamp_ns'])
                else:
                    capture_pos, _ = node.capture_pose(frame['stamp'])
                    cam_pos, cam_q = node.transform(cfg['ros']['frames']['camera_optical'], frame['stamp_ns'])
                    centers = [node.transform(f, frame['stamp_ns'])[0] for f in cfg['camera']['self_filter_frames']]
                    vision.update(frame['rgb'], frame['depth'], snap['intrinsic'], cam_pos, cam_q,
                                  capture_pos, frame['stamp'], centers, cfg['camera']['self_filter_radius_m'])
                    if args.save_rgbd:
                        np.savez_compressed(frames_dir/f'{frame["stamp"]:.6f}.npz', rgb=frame['rgb'],
                                            depth=frame['depth'], intrinsic=snap['intrinsic'],
                                            camera_position=cam_pos, camera_q_wxyz=cam_q,
                                            base_position=capture_pos)
                    last_frame = frame['stamp_ns']
                # Query at the latest measured pose; projection used the acquisition pose.
                snap = node.snapshot()
                odom = snap['odom']
                position, q, linear, angular = odom[1:]
                if np.linalg.norm(position-last_position) > cfg['safety']['max_pose_jump_m']:
                    raise RuntimeError('Odometry discontinuity during perception')
                if math.degrees(math.acos(np.clip(quaternion_matrix(q)[2, 2], -1, 1))) > cfg['safety']['max_tilt_deg']:
                    raise RuntimeError('Tilt guard during perception')
                now = time.monotonic()
                dt = now-last_power_time
                beta = math.exp(-dt/1.)
                power_ema = beta*power_ema+(1-beta)*(snap['energy']-last_energy)/dt
                last_energy, last_power_time = snap['energy'], now
                cells = vision.query(position, yaw_of(q), node.now_s())
                if ticks:
                    previous = normalized_command(node.last_motion)
                raw = observation(position, q, linear, angular, goal, previous, power_ema,
                                  1-(now-origin)/deadline, cells)
                action = actor.action(raw)
                observation_rows.append(raw.copy())
                action_rows.append(action.copy())
                observation_times.append(odom[0])
                requested = physical_command(action)
                command = physical_command(action, cfg['safety']['max_vx_m_s'], cfg['safety']['max_wz_rad_s'])
                phase = 'navigation'
                if not aligned:
                    phase = 'alignment'
                    angle = math.atan2(goal[1]-position[1], goal[0]-position[0])-yaw_of(q)
                    error = math.atan2(math.sin(angle), math.cos(angle))
                    stable = stable+1 if abs(error) <= math.radians(10) else 0
                    if stable >= 3:
                        aligned = True
                    elif now-origin >= 12:
                        status['outcome'] = 'alignment_timeout'
                        break
                    max_wz = cfg['safety']['max_wz_rad_s']
                    command = np.array([0., np.clip(1.5 * error, -max_wz, max_wz)])
                inference_time = time.monotonic()-tick
                if inference_time > cfg['timing']['max_inference_s']:
                    raise RuntimeError(f'Control pipeline took {inference_time:.3f}s; command rejected. '
                                       'See slow-pipeline troubleshooting in the guide.')
                # Newer images may have arrived during DINO. The command must
                # still expire according to the image actually used by this tick.
                timing = cfg['timing']
                image_limit = timing.get('max_image_age_s', timing['max_sensor_age_s'])
                used_age = max(node.fresh(frame['stamp'], image_limit),
                               node.fresh(frame['depth_stamp'], image_limit))
                used_deadline = time.monotonic()+image_limit-used_age
                if args.enable_motion and node.publisher.get_subscription_count() == 0:
                    raise RuntimeError('No subscriber on the configured velocity command topic')
                # Readiness/units are verified before enabling motion, never automatically.
                gate.set((command/5) if args.enable_motion else np.zeros(2), tick,
                         min(snap['input_deadline'], used_deadline))
                if zed_test_factory is not None:
                    node.publish_proposal(command)
                previous = normalized_command(command if args.enable_motion else [0., 0.])
                ticks += 1
                path_length += float(np.linalg.norm(position[:2]-last_position[:2]))
                last_position = position.copy()
                path_writer.writerow([now-origin, odom[0], *position, yaw_of(q), *goal, distance,
                                      linear[0], linear[1], angular[2], *requested, *command,
                                      *node.last_motion, snap['energy']-baseline_energy, power_ema,
                                      cells[:, 36].sum(), cells[:, 37].sum(), inference_time, phase])
                if time.monotonic()-last_status > 1:
                    print(f'{phase}: distance={distance:.2f}m, proposal vx,wz={command.round(3)}, '
                          f'real vx,wz={node.last_motion.round(4)}, '
                          f'energy={snap["energy"]-baseline_energy:.1f}J, pipeline={inference_time*1000:.0f}ms', flush=True)
                    last_status = time.monotonic()
                stopped.wait(max(0., 1/cfg['timing']['control_hz']-(time.monotonic()-tick)))
            gate.stop()
            status.update(energy_j=last_energy-baseline_energy, path_m=path_length,
                          elapsed_s=time.monotonic()-origin, final_distance_m=distance,
                          final_position_odom=position.tolist())
            with node.lock:
                status['energy_j'] = node.energy.joules-baseline_energy
    except KeyboardInterrupt:
        status['outcome'] = 'operator_interrupted'
    except Exception as exc:
        gate.stop()
        status.update(outcome='error', error=str(exc))
        traceback.print_exc(file=error_log)
        print(f'STOP: {exc}\nDetails: {run/"errors.log"}', file=sys.stderr, flush=True)
    finally:
        gate.stop()
        stopped.set()
        publisher_thread.join(timeout=2.)
        executor.shutdown(timeout_sec=2.)
        spin_thread.join(timeout=2.)
        node.destroy_node()
        rclpy.shutdown()
        status['wall_s'] = time.monotonic()-start_wall
        if observation_rows:
            np.savez_compressed(run/'observations.npz', raw_actor=np.stack(observation_rows),
                                normalized_actions=np.stack(action_rows), ros_times=observation_times)
        (run/'summary.json').write_text(json.dumps(status, indent=2)+'\n')
        trajectory.close()
        commands_file.close()
        error_log.close()
        print(f'FINISHED: {status["outcome"]}; results: {run}', flush=True)
    return 1 if status['outcome'] == 'error' else 0
