from pathlib import Path
from types import SimpleNamespace
import math
import numpy as np
import pytest
from spot_real.core import (resolve_goal, observation, physical_command, normalized_command,
                            CommandGate, JointEnergy, interpolate_pose)
from spot_real.images import rgb_array, depth_array
from spot_real.memory import EpisodeMap
from spot_real.settings import ROOT, load_yaml, validate_config, load_profile


def test_goal_is_fixed_after_initial_rotation_and_then_robot_turns():
    goal = resolve_goal([10, 20, .5], math.pi/2, relative=[2, -1])
    np.testing.assert_allclose(goal, [11, 22])
    q = [math.cos(math.pi/4), 0, 0, math.sin(math.pi/4)]
    raw = observation([10, 20, .5], q, [1, 2, 3], [4, 5, 6], goal, [-1, 0], 120, .8, np.zeros((81, 40)))
    np.testing.assert_allclose(raw[:2], [2, -1], atol=1e-6)
    np.testing.assert_allclose(raw[8:11], [0, 0, -1], atol=1e-6)
    raw2 = observation([11, 21, .5], [1, 0, 0, 0], [0]*3, [0]*3, goal, [-1, 0], 0, .5, np.zeros((81, 40)))
    np.testing.assert_allclose(raw2[:2], [0, 1])  # fixed target; now left of robot
    assert raw.shape == (3255,)


def test_odom_goal_independent_of_initial_pose():
    np.testing.assert_array_equal(resolve_goal([99, 99, 0], 2, odom=[4, 2]), [4, 2])
    with pytest.raises(ValueError):
        resolve_goal([0, 0, 0], 0, odom=[1, 2], relative=[1, 2])


def test_physical_stop_and_limits():
    np.testing.assert_allclose(physical_command([0, 0]), [.8, 0])
    np.testing.assert_allclose(physical_command([-1, 0]), [0, 0])
    np.testing.assert_allclose(physical_command([1, -1], .4, .5), [.4, -.5])
    np.testing.assert_allclose(normalized_command([0, 0]), [-1, 0])


def test_watchdog_expires_if_inference_or_sensors_stall():
    now = [10.]
    gate = CommandGate(.4, lambda: now[0])
    np.testing.assert_array_equal(gate.current(), [0, 0])
    gate.set([.3, -.2], 10., 10.2)
    np.testing.assert_array_equal(gate.current(), [.3, -.2])
    now[0] = 10.21
    np.testing.assert_array_equal(gate.current(), [0, 0])
    gate.set([.3, .2], 10., 20.)
    now[0] = 10.41
    np.testing.assert_array_equal(gate.current(), [0, 0])
    gate.set([.3, .2], 10.41, 20.)
    gate.stop()
    np.testing.assert_array_equal(gate.current(), [0, 0])


def test_joint_energy_uses_signed_torque_velocity_absolute_work_and_timestamps():
    meter = JointEnergy(max_gap=.2)
    meter.update(1., np.ones(12)*-2, np.ones(12)*3)  # 72 W
    meter.update(1.1, np.ones(12)*-4, np.ones(12)*3)  # 144 W
    assert meter.joules == pytest.approx(10.8)
    with pytest.raises(ValueError):
        meter.update(2., np.ones(12), np.ones(12))
    assert meter.joules == pytest.approx(10.8)  # never integrate across missing data


def test_timestamp_pose_interpolation_and_quaternion_sign():
    p, q = interpolate_pose((0., [0, 0, 0], [1, 0, 0, 0]),
                            (2., [2, 4, 0], [-1, 0, 0, 0]), 1.)
    np.testing.assert_allclose(p, [1, 2, 0])
    np.testing.assert_allclose(q, [1, 0, 0, 0])
    with pytest.raises(ValueError):
        interpolate_pose((0., [0]*3, [1, 0, 0, 0]), (1., [1]*3, [1, 0, 0, 0]), 2.)


def test_image_padding_channel_order_and_depth_endianness():
    msg = SimpleNamespace(encoding='bgra8', height=1, width=2, step=12,
                          data=bytes([1, 2, 3, 255, 10, 20, 30, 255, 0, 0, 0, 0]), is_bigendian=False)
    np.testing.assert_array_equal(rgb_array(msg), [[[3, 2, 1], [30, 20, 10]]])
    depth = SimpleNamespace(encoding='16UC1', height=1, width=2, step=4,
                            data=np.array([1000, 0], dtype='>u2').tobytes(), is_bigendian=True)
    result = depth_array(depth, .001)
    assert result[0, 0] == pytest.approx(1.)
    assert np.isnan(result[0, 1])


def test_remembered_cells_rotate_with_robot_without_inventing_unseen_data():
    memory = EpisodeMap()
    assert not memory.query([0, 0, .5], 0, 0).any()
    patch = np.array([[1., 0., 0.]])
    memory.update(patch, np.ones((1, 32))*3, np.empty((0, 3)), [0, 0, .5], 0.)
    forward = memory.query([0, 0, .5], 0., 1.)
    rotated = memory.query([0, 0, .5], math.pi/2, 2.)
    assert forward[:, 36].sum() == rotated[:, 36].sum() == 1
    assert forward[6*9+4, 36] == 1  # x=+1, y=0
    assert rotated[4*9+2, 36] == 1  # x=0, y=-1
    assert rotated[4*9+2, 38] == pytest.approx(2/90)
    assert not rotated[:, 37].any()  # no geometric support fabricated


def configured():
    cfg = load_yaml(ROOT/'config/hardware.yaml')
    cfg['ros']['topics'] = {k: '/fake/'+k for k in cfg['ros']['topics']}
    cfg['ros']['frames'] = dict(odom='odom', body='body', camera_optical='optical')
    cfg['energy']['joint_names'] = [f'joint{i}' for i in range(12)]
    return cfg


def test_default_config_blocks_motion_and_missing_hardware():
    incomplete = load_yaml(ROOT/'config/hardware.yaml')
    incomplete['ros']['topics']['rgb'] = 'CHANGE_ME'
    with pytest.raises(ValueError, match='ros.topics'):
        validate_config(incomplete)
    cfg = configured()
    cfg['safety']['frames_and_units_verified'] = False
    validate_config(cfg)
    with pytest.raises(ValueError, match='Motion disabled'):
        validate_config(cfg, motion=True)


@pytest.mark.parametrize('name', ['test12', 'test13'])
def test_exported_policy_matches_original_reference_and_never_updates_scalers(name):
    import torch
    from spot_real.policy import Actor
    torch.set_num_threads(2)
    _, directory, _ = load_profile(name)
    model = Actor.load(directory/'actor.pt')
    reference = np.load(directory/'reference.npz', allow_pickle=False)
    before = {k: v.clone() for k, v in model.normalizer.state_dict().items()}
    with torch.inference_mode():
        actual = model(torch.from_numpy(reference['observations'])).numpy()
    np.testing.assert_allclose(actual, reference['actions'], atol=2e-6, rtol=2e-6)
    for key, value in model.normalizer.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
