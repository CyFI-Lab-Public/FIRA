#!/usr/bin/env python3

import socket
import json
import time
import os
from datetime import datetime
from pymavlink import mavutil
import struct
import threading
from threading import Lock


class MAVLinkReceiver:
    def __init__(self, listen_port=14550, save_directory="received_messages"):
        self.listen_port = listen_port
        self.save_directory = save_directory
        self.sock = None
        self.running = False

        self.stats = {
            'total_packets': 0,
            'decoded_packets': 0,
            'decode_errors': 0,
            'bytes_received': 0,
            'start_time': time.time()
        }
        self.stats_lock = Lock()
        self.message_types_seen = {}

        self.setup_directories()

        self.mav = mavutil.mavlink.MAVLink(self)

    def setup_directories(self):
        try:
            if not os.path.exists(self.save_directory):
                os.makedirs(self.save_directory)

            common_types = ['RAW_IMU', 'SERVO_OUTPUT_RAW', 'ATTITUDE', 'LOCAL_POSITION_NED',
                            'GLOBAL_POSITION_INT', 'BATTERY_STATUS', 'GPS_RAW_INT', 'SYS_STATUS',
                            'SCALED_PRESSURE', 'DISTANCE_SENSOR', 'ACTUATOR_CONTROL_TARGET',
                            'ATTITUDE_TARGET', 'HEARTBEAT', 'ALTITUDE', 'ATTITUDE_QUATERNION',
                            'ESTIMATOR_STATUS', 'EXTENDED_SYS_STATE', 'HOME_POSITION',
                            'POSITION_TARGET_LOCAL_NED', 'VFR_HUD', 'MISSION_CURRENT', 'PING', 'VIBRATION']
            for msg_type in common_types:
                type_dir = os.path.join(self.save_directory, msg_type.lower())
                if not os.path.exists(type_dir):
                    os.makedirs(type_dir)

        except Exception as e:
            print(f"{e}")

    def start_receiver(self):
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.bind(('0.0.0.0', self.listen_port))
            self.sock.settimeout(1.0)
            self.running = True
            self.receive_loop()

        except Exception as e:
            print(f"{e}")
        finally:
            if self.sock:
                self.sock.close()

    def receive_loop(self):
        while self.running:
            try:
                data, addr = self.sock.recvfrom(1024)

                if data:
                    with self.stats_lock:
                        self.stats['total_packets'] += 1
                        self.stats['bytes_received'] += len(data)

                    self.process_mavlink_packet(data, addr)

            except socket.timeout:
                continue
            except Exception as e:
                print(f"{str(e)[:50]}")

    def process_mavlink_packet(self, packet_data, sender_addr):
        try:
            msgs = self.mav.parse_buffer(packet_data)

            if msgs:
                for msg in msgs:
                    if msg:
                        msg_type = msg.get_type()
                        with self.stats_lock:
                            self.message_types_seen[msg_type] = self.message_types_seen.get(msg_type, 0) + 1

                        self.decode_and_save_message(msg, sender_addr)
                        with self.stats_lock:
                            self.stats['decoded_packets'] += 1
            else:
                with self.stats_lock:
                    self.stats['decode_errors'] += 1
                print(f"unknown packet {sender_addr}")

        except Exception as e:
            with self.stats_lock:
                self.stats['decode_errors'] += 1
            print(f"{str(e)[:50]}")

    def safe_getattr(self, obj, attr, default=None):
        try:
            return getattr(obj, attr, default)
        except Exception:
            return default

    def decode_and_save_message(self, mavlink_msg, sender_addr):
        try:
            msg_type = mavlink_msg.get_type()
            timestamp = datetime.now()

            msg_dict = {
                'timestamp': timestamp.isoformat(),
                'sender_address': f"{sender_addr[0]}:{sender_addr[1]}",
                'message_type': msg_type,
                'sequence': self.safe_getattr(mavlink_msg, 'seq', 0),
                'system_id': self.safe_getattr(mavlink_msg, 'sysid', 0),
                'component_id': self.safe_getattr(mavlink_msg, 'compid', 0),
                'data': {}
            }

            data_fields = {}

            common_fields = [
                'time_usec', 'time_boot_ms', 'seq', 'sysid', 'compid',
                'x', 'y', 'z', 'vx', 'vy', 'vz', 'lat', 'lon', 'alt',
                'roll', 'pitch', 'yaw', 'rollspeed', 'pitchspeed', 'yawspeed',
                'xacc', 'yacc', 'zacc', 'xgyro', 'ygyro', 'zgyro', 'xmag', 'ymag', 'zmag',
                'press_abs', 'press_diff', 'temperature', 'fix_type', 'satellites_visible',
                'eph', 'epv', 'vel', 'cog', 'hdg', 'relative_alt', 'load', 'voltage_battery',
                'current_battery', 'battery_remaining', 'drop_rate_comm', 'errors_comm',
                'onboard_control_sensors_present', 'onboard_control_sensors_enabled',
                'onboard_control_sensors_health', 'errors_count1', 'errors_count2',
                'errors_count3', 'errors_count4', 'port', 'id', 'battery_function',
                'type', 'voltages', 'current_consumed', 'energy_consumed', 'time_remaining',
                'charge_state', 'min_distance', 'max_distance', 'current_distance',
                'orientation', 'covariance', 'group_mlx', 'controls'
            ]

            for i in range(1, 17):
                common_fields.append(f'servo{i}_raw')

            for field in common_fields:
                try:
                    if hasattr(mavlink_msg, field):
                        value = getattr(mavlink_msg, field)
                        if hasattr(value, '__iter__') and not isinstance(value, (str, bytes)):
                            value = list(value)
                        data_fields[field] = value
                except Exception:
                    continue

            metadata_fields = ['seq', 'sysid', 'compid', 'msgId']
            for field in metadata_fields:
                data_fields.pop(field, None)

            msg_dict['data'] = data_fields

            self.save_decoded_message(msg_dict, msg_type)

        except Exception as e:
            print(f"{str(e)[:50]}")

    def save_decoded_message(self, msg_dict, msg_type):
        try:
            clean_msg_type = msg_type.replace('UNKNOWN_', 'unknown_msg_')

            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            filename = f"{clean_msg_type.lower()}_{timestamp_str}.json"

            type_dir = os.path.join(self.save_directory, clean_msg_type.lower())
            if not os.path.exists(type_dir):
                os.makedirs(type_dir)

            file_path = os.path.join(type_dir, filename)

            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(msg_dict, f, indent=2, default=str)

        except Exception as e:
            print(f"{str(e)[:50]}")

    def stop_receiver(self):
        self.running = False
        print("Stopping MAVLink receiver...")

    def write(self, data):
        pass


def main():
    receiver = MAVLinkReceiver(listen_port=9999, save_directory="received_mavlink")

    try:
        receiver.start_receiver()
    except KeyboardInterrupt:
        print("\nReceived interrupt signal")
    finally:
        receiver.stop_receiver()


if __name__ == "__main__":
    main()