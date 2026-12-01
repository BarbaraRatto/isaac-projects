#!/usr/bin/env python3
"""Interactive topic/frame/joint setup; read-only ROS graph, never moves Spot."""
from pathlib import Path
import sys
import time
import json
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from spot_real.settings import load_yaml
import rclpy
from sensor_msgs.msg import CameraInfo, JointState
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data


def choose(title, choices):
    if not choices:
        raise RuntimeError(f'{title}: nessun topic compatibile. Avviare il driver e verificare ROS_DOMAIN_ID.')
    print('\n'+title)
    for i, item in enumerate(choices, 1):
        print(f'  {i}) {item}')
    while True:
        answer = input('Numero: ').strip()
        if answer.isdigit() and 1 <= int(answer) <= len(choices):
            return choices[int(answer)-1]


def receive(node, topic, cls):
    result = []
    sub = node.create_subscription(cls, topic, result.append, qos_profile_sensor_data)
    until = time.monotonic()+8
    while not result and time.monotonic() < until:
        rclpy.spin_once(node, timeout_sec=.2)
    node.destroy_subscription(sub)
    if not result:
        raise RuntimeError(f'Nessun messaggio da {topic}; controllare driver e QoS')
    return result[-1]


def main():
    cfg_path = ROOT/'config/hardware.yaml'
    cfg = load_yaml(cfg_path)
    rclpy.init(args=[])
    node = rclpy.create_node('spot_real_configuration_read_only')
    try:
        for _ in range(15):
            rclpy.spin_once(node, timeout_sec=.2)
        graph = node.get_topic_names_and_types()
        types = dict(graph)
        contracts = [('rgb', 'RGB COLOR rettificato, stessa camera della depth', 'sensor_msgs/msg/Image'),
                     ('depth', 'DEPTH allineata, non disparity', 'sensor_msgs/msg/Image'),
                     ('camera_info', 'CAMERA INFO della stessa immagine RGB rettificata', 'sensor_msgs/msg/CameraInfo'),
                     ('odom', 'ODOMETRY di Spot', 'nav_msgs/msg/Odometry'),
                     ('joints', 'JOINT STATE delle zampe di Spot', 'sensor_msgs/msg/JointState')]
        for key, title, kind in contracts:
            cfg['ros']['topics'][key] = choose(title, [topic for topic, kinds in graph if kind in kinds])
        candidates = [topic for topic, kinds in graph if any(k in kinds for k in
                       ('geometry_msgs/msg/Twist', 'geometry_msgs/msg/TwistStamped'))]
        command = choose('COMANDO VELOCITÀ del driver Spot; confermare con chi gestisce il robot', candidates)
        cfg['ros']['topics']['command'] = command
        cfg['ros']['command_type'] = next(k for k in types[command] if k in
                             ('geometry_msgs/msg/Twist', 'geometry_msgs/msg/TwistStamped'))
        info = receive(node, cfg['ros']['topics']['camera_info'], CameraInfo)
        odom = receive(node, cfg['ros']['topics']['odom'], Odometry)
        joints = receive(node, cfg['ros']['topics']['joints'], JointState)
        cfg['ros']['frames'].update(odom=odom.header.frame_id, body=odom.child_frame_id,
                                    camera_optical=info.header.frame_id)
        print('\nJOINTS ricevuti:', list(joints.name))
        print('Velocità disponibili:', len(joints.velocity), 'effort disponibili:', len(joints.effort))
        print('Seleziona i 12 giunti DELLE ZAMPE. Non includere eventuali giunti del braccio.')
        if len(joints.name) == 12 and input('Sono tutti e soli i 12 giunti delle zampe? [si/NO] ').lower() in ('si', 'sì'):
            cfg['energy']['joint_names'] = list(joints.name)
        else:
            for i, name in enumerate(joints.name, 1):
                print(i, name)
            indices = [int(s)-1 for s in input('12 numeri separati da spazio: ').split()]
            if len(indices) != 12 or len(set(indices)) != 12 or any(i < 0 or i >= len(joints.name) for i in indices):
                raise ValueError('Servono 12 numeri distinti validi')
            cfg['energy']['joint_names'] = [joints.name[i] for i in indices]
        # No automatic arming: physical checks are still needed after discovery.
        for key in cfg['safety']:
            if key.endswith('_verified'):
                cfg['safety'][key] = False
        backup = cfg_path.with_suffix('.before_setup.yaml')
        backup.write_text(cfg_path.read_text())
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        print('\nConfigurazione salvata:', cfg_path)
        print(json.dumps(cfg['ros'], indent=2))
        print('Ora seguire docs/COMANDI_PC_REALE.md: TF, montaggio, unità, filtro corpo e controlli senza movimento.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
