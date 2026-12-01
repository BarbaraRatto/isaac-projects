"""Frames, fixed goals, observation ordering, joint energy and command watchdog."""
import math
import threading
import time
import numpy as np
from .perception import quaternion_matrix


def normalized_quaternion(q):
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(norm-1) > .05:
        raise ValueError('Invalid orientation quaternion (internal order wxyz)')
    return q/norm


def yaw_of(q):
    r = quaternion_matrix(normalized_quaternion(q))
    return math.atan2(r[1, 0], r[0, 0])


def yaw_rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def resolve_goal(position, yaw, *, relative=None, odom=None):
    if (relative is None) == (odom is None):
        raise ValueError('Select exactly one goal mode')
    goal = np.asarray(odom if odom is not None else
                      np.asarray(position)[:2]+yaw_rotation(yaw)@np.asarray(relative), dtype=float)
    if goal.shape != (2,) or not np.isfinite(goal).all():
        raise ValueError('Goal must have two finite coordinates')
    return goal


def observation(position, q, linear_body, angular_body, goal, previous, power, time_left, cells):
    rotation = quaternion_matrix(normalized_quaternion(q))
    relative = yaw_rotation(yaw_of(q)).T@(np.asarray(goal)-np.asarray(position)[:2])
    state = np.concatenate((relative, linear_body, angular_body,
                            rotation.T@np.array([0., 0., -1.]), previous,
                            [power, np.clip(time_left, 0., 1.)]))
    cells = np.asarray(cells)
    if state.shape != (15,) or cells.shape != (81, 40):
        raise ValueError('Observation shape mismatch')
    result = np.concatenate((state, cells.ravel())).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Non-finite observation')
    return result


def physical_command(action, max_vx=1.6, max_wz=1.5):
    a = np.clip(np.asarray(action, dtype=float), -1., 1.)
    if a.shape != (2,) or not np.isfinite(a).all():
        raise ValueError('Invalid action')
    return np.array([min((a[0]+1)*.8, max_vx), np.clip(a[1]*1.5, -max_wz, max_wz)])


def normalized_command(command):
    vx, wz = command
    return np.array([vx/.8-1., wz/1.5], dtype=np.float32)


def interpolate_pose(a, b, stamp):
    """(timestamp, position, quaternion wxyz) -> timestamp-aligned base pose."""
    t = (stamp-a[0])/(b[0]-a[0]) if b[0] > a[0] else 0.
    if not 0 <= t <= 1:
        raise ValueError('Pose interpolation cannot extrapolate')
    qa, qb = normalized_quaternion(a[2]), normalized_quaternion(b[2])
    dot = float(qa@qb)
    if dot < 0:
        qb, dot = -qb, -dot
    if dot > .9995:
        q = qa+t*(qb-qa)
        q /= np.linalg.norm(q)
    else:
        angle = math.acos(np.clip(dot, -1, 1))
        q = (math.sin((1-t)*angle)*qa+math.sin(t*angle)*qb)/math.sin(angle)
    return np.asarray(a[1])*(1-t)+np.asarray(b[1])*t, q


class JointEnergy:
    """Integrate sum(abs(tau_i*qdot_i)); reject gaps, duplicate and reversed stamps."""
    def __init__(self, max_gap=.2):
        self.max_gap = max_gap
        self.last = None
        self.joules = 0.

    def update(self, stamp, velocity, effort):
        velocity, effort = np.asarray(velocity), np.asarray(effort)
        if velocity.shape != (12,) or effort.shape != (12,) or not np.isfinite([velocity, effort]).all():
            raise ValueError('Require finite measured velocity and effort for 12 leg joints')
        power = float(np.abs(velocity*effort).sum())
        if self.last is not None:
            dt = stamp-self.last[0]
            if dt <= 0 or dt > self.max_gap:
                self.last = (stamp, power)
                raise ValueError('Joint timestamps reversed/duplicated or missing samples')
            self.joules += .5*(self.last[1]+power)*dt
        self.last = (stamp, power)
        return power


class CommandGate:
    """Independent publisher reads a short-lived command; expired means physical zero.

    In-process protection only. The actual driver must have a VERIFIED command
    timeout for process/PC/network failure, and the operator retains the E-stop.
    """
    def __init__(self, ttl, clock=time.monotonic):
        self.ttl, self.clock = ttl, clock
        self.lock = threading.Lock()
        self.command = np.zeros(2)
        self.expires = 0.
        self.input_deadline = 0.

    def set(self, command, started_at, input_deadline):
        command = np.asarray(command, dtype=float)
        if command.shape != (2,) or not np.isfinite(command).all():
            raise ValueError('Invalid command')
        with self.lock:
            self.command = command.copy()
            self.expires = started_at+self.ttl
            self.input_deadline = input_deadline

    def stop(self):
        with self.lock:
            self.expires = 0.
            self.command[:] = 0

    def current(self):
        with self.lock:
            return (self.command.copy() if self.clock() < min(self.expires, self.input_deadline)
                    else np.zeros(2))
