"""Decode standard sensor_msgs/Image buffers, including padding and endianness.

No cv_bridge ABI dependency, no ROS imports; accepts objects with Image fields.
"""
import numpy as np


def image_array(msg):
    formats = {'rgb8': ('u1', 3), 'bgr8': ('u1', 3), 'rgba8': ('u1', 4),
               'bgra8': ('u1', 4), '32FC1': ('f4', 1), '16UC1': ('u2', 1)}
    if msg.encoding not in formats:
        raise ValueError(f'Unsupported Image encoding {msg.encoding}; need raw color or aligned depth')
    kind, channels = formats[msg.encoding]
    dtype = np.dtype(('>' if msg.is_bigendian else '<')+kind)
    height, width, step = msg.height, msg.width, msg.step
    row_bytes = width*channels*dtype.itemsize
    if height <= 0 or width <= 0 or step < row_bytes or len(msg.data) < height*step:
        raise ValueError('Malformed Image dimensions/step/buffer')
    array = np.ndarray((height, width, channels), dtype=dtype, buffer=msg.data,
                       strides=(step, dtype.itemsize*channels, dtype.itemsize))
    array = np.asarray(array, dtype=dtype.newbyteorder('=')).copy()
    return array[..., 0] if channels == 1 else array


def rgb_array(msg):
    if msg.encoding not in ('rgb8', 'bgr8', 'rgba8', 'bgra8'):
        raise ValueError('Use a color RGB/BGR Image topic (not mono or compressed)')
    rgb = image_array(msg)[..., :3]
    if msg.encoding.startswith('bgr'):
        rgb = rgb[..., ::-1]
    return np.ascontiguousarray(rgb)


def depth_array(msg, uint16_scale):
    if msg.encoding not in ('16UC1', '32FC1'):
        raise ValueError('Depth must be 32FC1 metres or 16UC1 with explicit scale')
    z = image_array(msg).astype(np.float32)
    if msg.encoding == '16UC1':
        z *= uint16_scale
    z[~np.isfinite(z) | (z <= 0)] = np.nan
    return z
