"""CLI utility to publish a timestamped /experiment/event marker during a trial."""

from __future__ import annotations

import argparse
import time
from typing import List, Optional

import rclpy
from rclpy.node import Node

from quadruped_telemetry_msgs.msg import ExperimentEvent


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description='Publish an /experiment/event marker (motion_start, disturbance_on, disturbance_off, video_sync, ...)'
    )
    parser.add_argument('event_type', help='Event type, e.g. motion_start, disturbance_on, disturbance_off, video_sync')
    parser.add_argument('--label', default='', help='Short human-readable label')
    parser.add_argument('--trial-id', default='', help='Optional trial ID')
    parser.add_argument('--note', default='', help='Detailed note')
    parser.add_argument('--clock-source', default='ros_system_clock', help='Clock source name')
    args, ros_args = parser.parse_known_args(argv)

    rclpy.init(args=ros_args)
    node = Node('event_marker_cli')
    pub = node.create_publisher(ExperimentEvent, '/experiment/event', 10)

    # Brief discovery wait so rosbag2 / trial_logger_node receives the message reliably
    time.sleep(0.4)

    msg = ExperimentEvent()
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.header.frame_id = 'base_link'
    msg.trial_id = str(args.trial_id)
    msg.event_type = str(args.event_type)
    msg.label = str(args.label or args.event_type)
    msg.note = str(args.note)
    msg.clock_source = str(args.clock_source)
    msg.host_monotonic_ns = int(time.monotonic_ns())

    pub.publish(msg)
    rclpy.spin_once(node, timeout_sec=0.1)
    time.sleep(0.2)
    node.get_logger().info(
        f'Published /experiment/event: type={msg.event_type}, label={msg.label}, '
        f'stamp={msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}'
    )
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
