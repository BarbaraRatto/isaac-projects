from pathlib import Path
import hashlib
import json
import math
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path):
    with Path(path).open() as stream:
        return yaml.safe_load(stream)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def load_profile(name):
    if name not in ('test12', 'test13'):
        raise ValueError('Unknown profile')
    profile = load_yaml(ROOT/'config'/f'{name}.yaml')
    directory = ROOT/profile['model_directory']
    manifest = json.loads((directory/'manifest.json').read_text())
    for filename, expected in manifest['files'].items():
        if digest(directory/filename) != expected:
            raise ValueError(f'Model checksum mismatch: {directory/filename}')
    for filename, expected in manifest['dino'].items():
        if digest(ROOT/'models/dinov2'/filename) != expected:
            raise ValueError(f'DINO checksum mismatch: {filename}')
    return profile, directory, manifest


def validate_config(cfg, motion=False):
    ros, timing = cfg['ros'], cfg['timing']
    for key, value in timing.items():
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'timing.{key} must be a finite positive number')
    if ros['sensor_reliability'] not in ('best_effort', 'reliable'):
        raise ValueError('ros.sensor_reliability must be best_effort or reliable')
    for section, keys in [('camera', ['uint16_depth_scale_m', 'sync_slop_s', 'self_filter_radius_m']),
                          ('energy', ['effort_scale_nm', 'max_joint_gap_s']),
                          ('safety', ['max_vx_m_s', 'max_wz_rad_s', 'max_tilt_deg', 'max_pose_jump_m'])]:
        for key in keys:
            value = cfg[section][key]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{section}.{key} must be a finite positive number')
    if not isinstance(cfg['camera']['self_filter_frames'], list):
        raise ValueError('camera.self_filter_frames must be a YAML list')
    for key in ('rgb', 'depth', 'camera_info', 'odom', 'joints', 'command'):
        if not ros['topics'].get(key) or 'CHANGE_ME' in ros['topics'][key]:
            raise ValueError(f'Configure ros.topics.{key} in config/hardware.yaml')
    for key in ('odom', 'body', 'camera_optical'):
        if not ros['frames'].get(key) or 'CHANGE_ME' in ros['frames'][key]:
            raise ValueError(f'Configure ros.frames.{key}')
    if ros['command_type'] not in ('geometry_msgs/msg/Twist', 'geometry_msgs/msg/TwistStamped'):
        raise ValueError('Only Twist / TwistStamped supported; other driver types need an adapter')
    joints = cfg['energy']['joint_names']
    if len(joints) != 12 or len(set(joints)) != 12:
        raise ValueError('List the 12 distinct LEG joint names in energy.joint_names (no arm)')
    if cfg['energy']['effort_scale_nm'] <= 0 or not 0 < cfg['camera']['uint16_depth_scale_m'] <= 1:
        raise ValueError('Invalid effort/depth units')
    if cfg['camera']['intrinsics'] not in ('P', 'K'):
        raise ValueError('camera.intrinsics must be P (rectified) or K')
    if not 0 < cfg['safety']['max_vx_m_s'] <= 1.6 or not 0 < cfg['safety']['max_wz_rad_s'] <= 1.5:
        raise ValueError('Velocity limits outside training bounds')
    if not 0 < timing['control_hz'] <= 5 or timing['publish_hz'] < 10:
        raise ValueError('Control <=5 Hz, command watchdog publisher >=10 Hz required')
    if not 0 < timing['max_inference_s'] < timing['command_ttl_s'] <= 1.0:
        raise ValueError('Require 0 < max_inference_s < command_ttl_s <= 1.0')
    if motion:
        for key in ('frames_and_units_verified', 'camera_mount_verified', 'driver_timeout_verified',
                    'effort_is_joint_torque_verified', 'self_filter_verified'):
            if cfg['safety'].get(key) is not True:
                raise ValueError(f'Motion disabled until safety.{key}=true after real checks')
        if not cfg['camera']['self_filter_frames']:
            raise ValueError('Configure body/link TF frames for the self-return filter')
