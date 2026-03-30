import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
import socket
import json
import numpy as np
import threading
import time
from threading import Lock
import importlib
from rclpy_message_converter import message_converter
from pymavlink import mavutil
import struct


class Bridge(Node):
    def __init__(self, sensor_config, udp_target, mavlink_connection_string):
        super().__init__('bridge')

        self.udp_target = udp_target
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.mavlink_connection = mavutil.mavlink_connection(mavlink_connection_string)
        self.mavlink_messages = {}
        self.mavlink_lock = Lock()
        self.mav = self.mavlink_connection.mav
        self.bandwidth_tracker = {
            'bytes_sent': 0,
            'last_reset_time': time.time(),
            'window_size': 1.0,
            'max_bandwidth': 50 * 1024,
            'current_rate': 0.0,
            'last_report_time': time.time(),
            'report_interval': 5.0
        }
        self.bandwidth_lock = Lock()
        self.ros_subscriptions = []
        self.ros_data = {}
        self.ros_lock = Lock()
        self.fused_data = {}
        self.fused_lock = Lock()
        self.qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        self.setup_ros_subscriptions(sensor_config)
        self.mavlink_thread = threading.Thread(target=self.mavlink_listener, daemon=True)
        self.mavlink_thread.start()
        self.fusion_thread = threading.Thread(target=self.data_fusion_loop, daemon=True)
        self.fusion_thread.start()

    def setup_ros_subscriptions(self, sensor_config):
        successful_subscriptions = 0

        for sensor in sensor_config:
            message_type, topic = self.load_message_type(sensor["message_type"])
            if message_type is not None:
                try:
                    ros_subscription = self.create_subscription(
                        message_type,
                        sensor["topic"],
                        lambda msg, topic=sensor["topic"]: self.ros_callback(msg, topic),
                        self.qos_profile
                    )
                    self.ros_subscriptions.append(ros_subscription)
                    print(f"ROS_SUB: {topic}")
                    successful_subscriptions += 1
                except Exception as e:
                    print(f"{sensor['topic']}: {e}")
            else:
                print(f"{sensor['topic']}: not found")

    def load_message_type(self, message_type_str):
        module_name, class_name = message_type_str.rsplit(".", 1)
        try:
            module = importlib.import_module(module_name)
            message_type = getattr(module, class_name)
            return message_type, message_type_str
        except (ImportError, AttributeError) as e:
            return None, None

    def ros_callback(self, msg, topic):
        try:
            data = message_converter.convert_ros_message_to_dictionary(msg)
            with self.ros_lock:
                self.ros_data[topic] = {
                    'timestamp': time.time(),
                    'data': data,
                    'source': 'ROS'
                }
        except Exception as e:
            print(f"{topic}: {e}")

    def make_json_serializable(self, obj):
        if isinstance(obj, dict):
            return {k: self.make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self.make_json_serializable(v) for v in obj]
        elif isinstance(obj, tuple):
            return list(obj)
        elif isinstance(obj, (int, float, str, bool, type(None))):
            return obj
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif hasattr(obj, 'get_type') and hasattr(obj, 'to_dict'):
            try:
                return self.make_json_serializable(obj.to_dict())
            except Exception as e:
                return str(obj)
        elif 'mavlink' in str(type(obj)).lower():
            return str(obj)
        elif hasattr(obj, '__dict__'):
            return self.make_json_serializable(obj.__dict__)
        else:
            return str(obj)

    def mavlink_listener(self):
        while True:
            try:
                msg = self.mavlink_connection.recv_match(blocking=True, timeout=1.0)
                if msg is not None:
                    msg_dict = msg.to_dict()
                    msg_type = msg.get_type()

                    try:
                        serializable_dict = self.make_json_serializable(msg_dict)
                    except Exception as serial_error:

                        serializable_dict = {}
                        for k, v in msg_dict.items():
                            try:
                                serializable_dict[k] = self.make_json_serializable(v)
                            except:
                                serializable_dict[k] = str(v)

                    with self.mavlink_lock:
                        self.mavlink_messages[msg_type] = {
                            'timestamp': time.time(),
                            'data': serializable_dict,
                            'source': 'MAVLink',
                            'raw_packet': msg.pack(self.mav)
                        }

            except Exception as e:
                if "timed out" not in str(e).lower():
                    print(f"{e}")
                time.sleep(0.1)

    def safe_float_to_int(self, value, default=0, scale=1):
        try:
            if np.isnan(value) or np.isinf(value):
                return default
            return int(value * scale)
        except (TypeError, ValueError):
            return default

    def safe_get_value(self, data, key, default=0):
        try:
            value = data.get(key, default)
            if isinstance(value, (list, tuple)) and len(value) > 0:
                return value
            elif isinstance(value, (int, float)):
                if np.isnan(value) or np.isinf(value):
                    return default
                return value
            else:
                return default
        except (TypeError, AttributeError):
            return default

    def convert_ros_to_mavlink_format(self, topic, ros_data):
        mavlink_equivalent = None
        topic_mapping = {
            '/fmu/out/sensor_combined': self.create_mavlink_raw_imu,
            '/fmu/out/actuator_outputs': self.create_mavlink_servo_output,
            '/fmu/out/actuator_controls_status_0': self.create_mavlink_actuator_control_target,
            '/fmu/out/vehicle_attitude': self.create_mavlink_attitude,
            '/fmu/out/vehicle_local_position': self.create_mavlink_local_position,
            '/fmu/out/vehicle_global_position': self.create_mavlink_global_position,
            '/fmu/out/battery_status': self.create_mavlink_battery_status,
            '/fmu/out/sensor_gps': self.create_mavlink_gps_raw,
            '/fmu/out/vehicle_status': self.create_mavlink_sys_status,
            '/fmu/out/sensor_accel': self.create_mavlink_raw_imu_accel,
            '/fmu/out/sensor_baro': self.create_mavlink_scaled_pressure,
            '/fmu/out/distance_sensor': self.create_mavlink_distance_sensor,
        }

        if topic in topic_mapping:
            try:
                mavlink_equivalent = topic_mapping[topic](ros_data)
            except Exception as e:
                pass

        return mavlink_equivalent

    def create_mavlink_raw_imu(self, data):
        accel = self.safe_get_value(data, 'accelerometer_m_s2', [0, 0, 0])
        gyro = self.safe_get_value(data, 'gyro_rad', [0, 0, 0])
        mag = self.safe_get_value(data, 'magnetometer_ga', [0, 0, 0])

        return {
            'type': 'RAW_IMU',
            'time_usec': self.safe_float_to_int(data.get('timestamp', 0), scale=1e6),
            'xacc': self.safe_float_to_int(accel[0] if len(accel) > 0 else 0, scale=1000),
            'yacc': self.safe_float_to_int(accel[1] if len(accel) > 1 else 0, scale=1000),
            'zacc': self.safe_float_to_int(accel[2] if len(accel) > 2 else 0, scale=1000),
            'xgyro': self.safe_float_to_int(gyro[0] if len(gyro) > 0 else 0, scale=1000),
            'ygyro': self.safe_float_to_int(gyro[1] if len(gyro) > 1 else 0, scale=1000),
            'zgyro': self.safe_float_to_int(gyro[2] if len(gyro) > 2 else 0, scale=1000),
            'xmag': self.safe_float_to_int(mag[0] if len(mag) > 0 else 0, scale=1000),
            'ymag': self.safe_float_to_int(mag[1] if len(mag) > 1 else 0, scale=1000),
            'zmag': self.safe_float_to_int(mag[2] if len(mag) > 2 else 0, scale=1000),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_servo_output(self, data):
        output = self.safe_get_value(data, 'output', [0] * 16)
        if not isinstance(output, (list, tuple)):
            output = [0] * 16
        else:
            output = list(output)[:16]
            output += [0] * (16 - len(output))

        return {
            'type': 'SERVO_OUTPUT_RAW',
            'time_usec': self.safe_float_to_int(data.get('timestamp', 0), scale=1e6),
            'port': 0,
            **{f'servo{i + 1}_raw': self.safe_float_to_int(output[i]) for i in range(16)},
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_attitude(self, data):
        q = self.safe_get_value(data, 'q', [1, 0, 0, 0])
        if not isinstance(q, (list, tuple)) or len(q) < 4:
            q = [1, 0, 0, 0]

        return {
            'type': 'ATTITUDE',
            'time_boot_ms': self.safe_float_to_int(data.get('timestamp', 0), scale=1000),
            'roll': self.safe_get_value(data, 'roll', q[1] if len(q) > 1 else 0),
            'pitch': self.safe_get_value(data, 'pitch', q[2] if len(q) > 2 else 0),
            'yaw': self.safe_get_value(data, 'yaw', q[3] if len(q) > 3 else 0),
            'rollspeed': self.safe_get_value(data, 'rollspeed', 0),
            'pitchspeed': self.safe_get_value(data, 'pitchspeed', 0),
            'yawspeed': self.safe_get_value(data, 'yawspeed', 0),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_local_position(self, data):
        return {
            'type': 'LOCAL_POSITION_NED',
            'time_boot_ms': self.safe_float_to_int(data.get('timestamp', 0), scale=1000),
            'x': self.safe_get_value(data, 'x', 0),
            'y': self.safe_get_value(data, 'y', 0),
            'z': self.safe_get_value(data, 'z', 0),
            'vx': self.safe_get_value(data, 'vx', 0),
            'vy': self.safe_get_value(data, 'vy', 0),
            'vz': self.safe_get_value(data, 'vz', 0),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_global_position(self, data):
        return {
            'type': 'GLOBAL_POSITION_INT',
            'time_boot_ms': self.safe_float_to_int(data.get('timestamp', 0), scale=1000),
            'lat': self.safe_float_to_int(data.get('lat', 0), scale=1e7),
            'lon': self.safe_float_to_int(data.get('lon', 0), scale=1e7),
            'alt': self.safe_float_to_int(data.get('alt', 0), scale=1000),
            'relative_alt': self.safe_float_to_int(data.get('alt', 0), scale=1000),
            'vx': self.safe_float_to_int(data.get('vx', 0), scale=100),
            'vy': self.safe_float_to_int(data.get('vy', 0), scale=100),
            'vz': self.safe_float_to_int(data.get('vz', 0), scale=100),
            'hdg': self.safe_float_to_int(data.get('hdg', 0), scale=100),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_battery_status(self, data):
        voltages = self.safe_get_value(data, 'voltage_v', 0)
        if isinstance(voltages, (int, float)):
            voltages = [voltages] + [0] * 9
        elif isinstance(voltages, (list, tuple)):
            voltages = list(voltages) + [0] * (10 - len(voltages))
        else:
            voltages = [0] * 10

        return {
            'type': 'BATTERY_STATUS',
            'id': self.safe_float_to_int(data.get('id', 0)),
            'battery_function': 0,
            'type': 0,
            'temperature': self.safe_float_to_int(data.get('temperature', 0), scale=100),
            'voltages': [self.safe_float_to_int(v, scale=1000) for v in voltages[:10]],
            'current_battery': self.safe_float_to_int(data.get('current_a', 0), scale=100),
            'current_consumed': self.safe_float_to_int(data.get('discharged_mah', 0)),
            'energy_consumed': self.safe_float_to_int(
                data.get('discharged_mah', 0) * self.safe_get_value(data, 'voltage_v', 0)),
            'battery_remaining': self.safe_float_to_int(data.get('remaining', 0), scale=100),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_gps_raw(self, data):
        return {
            'type': 'GPS_RAW_INT',
            'time_usec': self.safe_float_to_int(data.get('timestamp', 0)),
            'fix_type': self.safe_float_to_int(data.get('fix_type', 0)),
            'lat': self.safe_float_to_int(data.get('latitude_deg', 0), scale=1e7),
            'lon': self.safe_float_to_int(data.get('longitude_deg', 0), scale=1e7),
            'alt': self.safe_float_to_int(data.get('altitude_msl_m', 0), scale=1000),
            'eph': self.safe_float_to_int(data.get('hdop', 0), scale=100),
            'epv': self.safe_float_to_int(data.get('vdop', 0), scale=100),
            'vel': self.safe_float_to_int(data.get('vel_m_s', 0), scale=100),
            'cog': self.safe_float_to_int(data.get('cog_rad', 0) * 180 / 3.14159, scale=100),
            'satellites_visible': self.safe_float_to_int(data.get('satellites_used', 0)),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_sys_status(self, data):
        return {
            'type': 'SYS_STATUS',
            'onboard_control_sensors_present': self.safe_float_to_int(data.get('onboard_control_sensors_present', 0)),
            'onboard_control_sensors_enabled': self.safe_float_to_int(data.get('onboard_control_sensors_enabled', 0)),
            'onboard_control_sensors_health': self.safe_float_to_int(data.get('onboard_control_sensors_health', 0)),
            'load': self.safe_float_to_int(data.get('load', 0), scale=1000),
            'voltage_battery': self.safe_float_to_int(data.get('voltage_battery', 0), scale=1000),
            'current_battery': self.safe_float_to_int(data.get('current_battery', 0), scale=100),
            'battery_remaining': self.safe_float_to_int(data.get('battery_remaining', 0)),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_raw_imu_accel(self, data):
        return {
            'type': 'RAW_IMU_ACCEL',
            'time_usec': self.safe_float_to_int(data.get('timestamp', 0)),
            'xacc': self.safe_float_to_int(data.get('x', 0), scale=1000),
            'yacc': self.safe_float_to_int(data.get('y', 0), scale=1000),
            'zacc': self.safe_float_to_int(data.get('z', 0), scale=1000),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_scaled_pressure(self, data):
        return {
            'type': 'SCALED_PRESSURE',
            'time_boot_ms': self.safe_float_to_int(data.get('timestamp', 0), scale=1000),
            'press_abs': self.safe_get_value(data, 'pressure_pa', 0) / 100.0,
            'press_diff': 0,
            'temperature': self.safe_float_to_int(data.get('temperature', 0), scale=100),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_distance_sensor(self, data):
        return {
            'type': 'DISTANCE_SENSOR',
            'time_boot_ms': self.safe_float_to_int(data.get('timestamp', 0), scale=1000),
            'min_distance': self.safe_float_to_int(data.get('min_distance', 0), scale=100),
            'max_distance': self.safe_float_to_int(data.get('max_distance', 0), scale=100),
            'current_distance': self.safe_float_to_int(data.get('current_distance', 0), scale=100),
            'type': self.safe_float_to_int(data.get('type', 0)),
            'id': self.safe_float_to_int(data.get('id', 0)),
            'orientation': self.safe_float_to_int(data.get('orientation', 0)),
            'covariance': self.safe_float_to_int(data.get('variance', 0), scale=100),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_actuator_control_target(self, data):
        controls = self.safe_get_value(data, 'control', [0] * 8)
        if not isinstance(controls, (list, tuple)):
            controls = [0] * 8
        else:
            controls = list(controls)[:8]
            controls += [0] * (8 - len(controls))

        return {
            'type': 'ACTUATOR_CONTROL_TARGET',
            'time_usec': self.safe_float_to_int(data.get('timestamp', 0), scale=1e6),
            'group_mlx': 0,
            'controls': [self.safe_get_value({}, '', c) for c in controls],
            'source': 'ROS_CONVERTED'
        }

    def data_fusion_loop(self):
        while True:
            try:
                current_time = time.time()
                fused_update = {}
                with self.mavlink_lock:
                    for msg_type, msg_data in self.mavlink_messages.items():
                        if current_time - msg_data['timestamp'] < 1.0:
                            fused_update[f"mavlink_{msg_type}"] = msg_data

                conversion_errors = 0
                successful_conversions = 0
                with self.ros_lock:
                    for topic, msg_data in self.ros_data.items():
                        if current_time - msg_data['timestamp'] < 1.0:
                            fused_update[f"ros_{topic}"] = msg_data
                            try:
                                mavlink_equiv = self.convert_ros_to_mavlink_format(topic, msg_data['data'])
                                if mavlink_equiv:
                                    fused_update[f"converted_{topic}"] = {
                                        'timestamp': msg_data['timestamp'],
                                        'data': mavlink_equiv,
                                        'source': 'ROS_CONVERTED'
                                    }
                                    successful_conversions += 1
                            except Exception as e:
                                conversion_errors += 1
                                if conversion_errors % 50 == 1:
                                    print(f"{topic}, {str(e)[:50]}")

                if fused_update:
                    with self.fused_lock:
                        self.fused_data = fused_update
                    try:
                        serializable_data = self.make_json_serializable(fused_update)
                        self.send_udp_message(json.dumps(serializable_data, indent=2))
                    except Exception as e:
                        print(f"{str(e)[:50]}")

                time.sleep(0.1)

            except Exception as e:
                print(f"{str(e)[:50]}")
                time.sleep(0.1)

    def send_udp_message(self, message):
        try:
            encoded_message = message.encode()
            self.sock.sendto(encoded_message, self.udp_target)
            return True
        except Exception as e:
            print(f"{str(e)[:30]}")
            return False

    def safe_uint32(self, value, default=0):
        try:
            val = int(value) if value is not None else default
            return max(0, min(4294967295, val))
        except (ValueError, TypeError):
            return default

    def safe_uint16(self, value, default=0):
        try:
            val = int(value) if value is not None else default
            return max(0, min(65535, val))
        except (ValueError, TypeError):
            return default

    def safe_int16(self, value, default=0):
        try:
            val = int(value) if value is not None else default
            return max(-32768, min(32767, val))
        except (ValueError, TypeError):
            return default

    def encode_mavlink_message(self, msg_dict):
        try:
            msg_type = msg_dict.get('type', '')

            if msg_type == 'RAW_IMU':
                msg = self.mav.raw_imu_encode(
                    self.safe_uint32(msg_dict.get('time_usec', 0)),
                    self.safe_int16(msg_dict.get('xacc', 0)),
                    self.safe_int16(msg_dict.get('yacc', 0)),
                    self.safe_int16(msg_dict.get('zacc', 0)),
                    self.safe_int16(msg_dict.get('xgyro', 0)),
                    self.safe_int16(msg_dict.get('ygyro', 0)),
                    self.safe_int16(msg_dict.get('zgyro', 0)),
                    self.safe_int16(msg_dict.get('xmag', 0)),
                    self.safe_int16(msg_dict.get('ymag', 0)),
                    self.safe_int16(msg_dict.get('zmag', 0))
                )
            elif msg_type == 'SERVO_OUTPUT_RAW':
                msg = self.mav.servo_output_raw_encode(
                    self.safe_uint32(msg_dict.get('time_usec', 0)),
                    self.safe_uint16(msg_dict.get('port', 0)),
                    self.safe_uint16(msg_dict.get('servo1_raw', 0)),
                    self.safe_uint16(msg_dict.get('servo2_raw', 0)),
                    self.safe_uint16(msg_dict.get('servo3_raw', 0)),
                    self.safe_uint16(msg_dict.get('servo4_raw', 0)),
                    self.safe_uint16(msg_dict.get('servo5_raw', 0)),
                    self.safe_uint16(msg_dict.get('servo6_raw', 0)),
                    self.safe_uint16(msg_dict.get('servo7_raw', 0)),
                    self.safe_uint16(msg_dict.get('servo8_raw', 0))
                )
            elif msg_type == 'ATTITUDE':
                msg = self.mav.attitude_encode(
                    self.safe_uint32(msg_dict.get('time_boot_ms', 0)),
                    float(msg_dict.get('roll', 0.0)),
                    float(msg_dict.get('pitch', 0.0)),
                    float(msg_dict.get('yaw', 0.0)),
                    float(msg_dict.get('rollspeed', 0.0)),
                    float(msg_dict.get('pitchspeed', 0.0)),
                    float(msg_dict.get('yawspeed', 0.0))
                )
            elif msg_type == 'LOCAL_POSITION_NED':
                msg = self.mav.local_position_ned_encode(
                    self.safe_uint32(msg_dict.get('time_boot_ms', 0)),
                    float(msg_dict.get('x', 0.0)),
                    float(msg_dict.get('y', 0.0)),
                    float(msg_dict.get('z', 0.0)),
                    float(msg_dict.get('vx', 0.0)),
                    float(msg_dict.get('vy', 0.0)),
                    float(msg_dict.get('vz', 0.0))
                )
            elif msg_type == 'GLOBAL_POSITION_INT':
                msg = self.mav.global_position_int_encode(
                    self.safe_uint32(msg_dict.get('time_boot_ms', 0)),
                    self.safe_int16(msg_dict.get('lat', 0)),
                    self.safe_int16(msg_dict.get('lon', 0)),
                    self.safe_int16(msg_dict.get('alt', 0)),
                    self.safe_int16(msg_dict.get('relative_alt', 0)),
                    self.safe_int16(msg_dict.get('vx', 0)),
                    self.safe_int16(msg_dict.get('vy', 0)),
                    self.safe_int16(msg_dict.get('vz', 0)),
                    self.safe_uint16(msg_dict.get('hdg', 0))
                )
            elif msg_type == 'BATTERY_STATUS':
                voltages = msg_dict.get('voltages', [65535] * 10)
                if not isinstance(voltages, list) or len(voltages) != 10:
                    voltages = [self.safe_uint16(v) for v in (voltages[:10] if isinstance(voltages, list) else [])] + [
                        65535] * (10 - min(10, len(voltages) if isinstance(voltages, list) else 0))

                voltages_ext = msg_dict.get('voltages_ext', [0] * 4)
                if not isinstance(voltages_ext, list) or len(voltages_ext) != 4:
                    voltages_ext = [self.safe_uint16(v) for v in
                                    (voltages_ext[:4] if isinstance(voltages_ext, list) else [])] + [0] * (
                                           4 - min(4, len(voltages_ext) if isinstance(voltages_ext, list) else 0))

                msg = self.mav.battery_status_encode(
                    self.safe_uint16(msg_dict.get('id', 0)),
                    self.safe_uint16(msg_dict.get('battery_function', 0)),
                    self.safe_uint16(msg_dict.get('type', 0)),
                    self.safe_int16(msg_dict.get('temperature', 32767)),
                    voltages,
                    self.safe_int16(msg_dict.get('current_battery', -1)),
                    self.safe_int16(msg_dict.get('current_consumed', -1)),
                    self.safe_int16(msg_dict.get('energy_consumed', -1)),
                    self.safe_int16(msg_dict.get('battery_remaining', -1)),
                    self.safe_uint32(msg_dict.get('time_remaining', 0)),
                    self.safe_uint16(msg_dict.get('charge_state', 0)),
                    voltages_ext,
                    self.safe_uint16(msg_dict.get('mode', 0)),
                    self.safe_uint32(msg_dict.get('fault_bitmask', 0))
                )
            elif msg_type == 'GPS_RAW_INT':
                msg = self.mav.gps_raw_int_encode(
                    self.safe_uint32(msg_dict.get('time_usec', 0)),
                    self.safe_uint16(msg_dict.get('fix_type', 0)),
                    self.safe_int16(msg_dict.get('lat', 0)),
                    self.safe_int16(msg_dict.get('lon', 0)),
                    self.safe_int16(msg_dict.get('alt', 0)),
                    self.safe_uint16(msg_dict.get('eph', 65535)),
                    self.safe_uint16(msg_dict.get('epv', 65535)),
                    self.safe_uint16(msg_dict.get('vel', 65535)),
                    self.safe_uint16(msg_dict.get('cog', 65535)),
                    self.safe_uint16(msg_dict.get('satellites_visible', 255))
                )
            elif msg_type == 'SYS_STATUS':
                msg = self.mav.sys_status_encode(
                    self.safe_uint32(msg_dict.get('onboard_control_sensors_present', 0)),
                    self.safe_uint32(msg_dict.get('onboard_control_sensors_enabled', 0)),
                    self.safe_uint32(msg_dict.get('onboard_control_sensors_health', 0)),
                    self.safe_uint16(msg_dict.get('load', 0)),
                    self.safe_uint16(msg_dict.get('voltage_battery', 0)),
                    self.safe_int16(msg_dict.get('current_battery', -1)),
                    self.safe_int16(msg_dict.get('battery_remaining', -1)),
                    self.safe_uint16(msg_dict.get('drop_rate_comm', 0)),
                    self.safe_uint16(msg_dict.get('errors_comm', 0)),
                    self.safe_uint16(msg_dict.get('errors_count1', 0)),
                    self.safe_uint16(msg_dict.get('errors_count2', 0)),
                    self.safe_uint16(msg_dict.get('errors_count3', 0)),
                    self.safe_uint16(msg_dict.get('errors_count4', 0))
                )
            elif msg_type == 'SCALED_PRESSURE':
                msg = self.mav.scaled_pressure_encode(
                    self.safe_uint32(msg_dict.get('time_boot_ms', 0)),
                    float(msg_dict.get('press_abs', 0.0)),
                    float(msg_dict.get('press_diff', 0.0)),
                    self.safe_int16(msg_dict.get('temperature', 0))
                )
            elif msg_type == 'DISTANCE_SENSOR':
                msg = self.mav.distance_sensor_encode(
                    self.safe_uint32(msg_dict.get('time_boot_ms', 0)),
                    self.safe_uint16(msg_dict.get('min_distance', 0)),
                    self.safe_uint16(msg_dict.get('max_distance', 0)),
                    self.safe_uint16(msg_dict.get('current_distance', 0)),
                    self.safe_uint16(msg_dict.get('type', 0)),
                    self.safe_uint16(msg_dict.get('id', 0)),
                    self.safe_uint16(msg_dict.get('orientation', 0)),
                    self.safe_uint16(msg_dict.get('covariance', 0)),
                    float(msg_dict.get('horizontal_fov', 0.0)),
                    float(msg_dict.get('vertical_fov', 0.0)),
                    msg_dict.get('quaternion', [0.0] * 4),
                    self.safe_uint16(msg_dict.get('signal_quality', 0))
                )
            elif msg_type == 'ACTUATOR_CONTROL_TARGET':
                msg = self.mav.actuator_control_target_encode(
                    self.safe_uint32(msg_dict.get('time_usec', 0)),
                    self.safe_uint16(msg_dict.get('group_mlx', 0)),
                    msg_dict.get('controls', [0.0] * 8)
                )
            elif msg_type == 'RAW_IMU_ACCEL':

                msg = self.mav.raw_imu_encode(
                    self.safe_uint32(msg_dict.get('time_usec', 0)),
                    self.safe_int16(msg_dict.get('xacc', 0)),
                    self.safe_int16(msg_dict.get('yacc', 0)),
                    self.safe_int16(msg_dict.get('zacc', 0)),
                    self.safe_int16(msg_dict.get('xgyro', 0)),
                    self.safe_int16(msg_dict.get('ygyro', 0)),
                    self.safe_int16(msg_dict.get('zgyro', 0)),
                    self.safe_int16(msg_dict.get('xmag', 0)),
                    self.safe_int16(msg_dict.get('ymag', 0)),
                    self.safe_int16(msg_dict.get('zmag', 0))
                )
            else:

                if str(msg_type) == '0' or str(msg_type).isdigit():
                    return None

                print(f"unknown: {msg_type}")
                return None

            return msg.pack(self.mav)

        except Exception as e:
            print(f"encode err: {msg_type}, {str(e)[:50]}")
            return None

    def send_mavlink_packet(self, packet_data):
        try:
            if packet_data is None:
                return False
            self.sock.sendto(packet_data, self.udp_target)
            return True

        except Exception as e:
            print(f"{str(e)[:30]}")
            return False

    @staticmethod
    def check_available_px4_messages():
        try:
            import px4_msgs.msg as px4_msg
            available_msgs = [attr for attr in dir(px4_msg) if not attr.startswith('_')]
            print(f"{len(available_msgs)} available types")
            return available_msgs
        except ImportError as e:
            print(f"{e}")
            return []

    def setup_ros_subscriptions(self, sensor_config):
        successful_subscriptions = 0

        for sensor in sensor_config:
            message_type, topic = self.load_message_type(sensor["message_type"])
            if message_type is not None:
                try:
                    ros_subscription = self.create_subscription(
                        message_type,
                        sensor["topic"],
                        lambda msg, topic=sensor["topic"]: self.ros_callback(msg, topic),
                        self.qos_profile
                    )
                    self.ros_subscriptions.append(ros_subscription)
                    successful_subscriptions += 1
                except Exception as e:
                    self.get_logger().error(f"{sensor['topic']}: {e}")
            else:
                self.get_logger().warning(f"{sensor['topic']} message type not found")

    def load_message_type(self, message_type_str):
        module_name, class_name = message_type_str.rsplit(".", 1)
        try:
            module = importlib.import_module(module_name)
            message_type = getattr(module, class_name)
            return message_type, message_type_str
        except (ImportError, AttributeError) as e:
            self.get_logger().error(f"Error loading message type '{message_type_str}': {e}")
            return None, None

    def ros_callback(self, msg, topic):
        try:
            data = message_converter.convert_ros_message_to_dictionary(msg)
            with self.ros_lock:
                self.ros_data[topic] = {
                    'timestamp': time.time(),
                    'data': data,
                    'source': 'ROS'
                }
        except Exception as e:
            self.get_logger().error(f"{topic}: {e}")

    def mavlink_listener(self):
        self.get_logger().info("starting")

        while True:
            try:
                msg = self.mavlink_connection.recv_match(blocking=True, timeout=1.0)
                if msg is not None:
                    msg_dict = msg.to_dict()
                    msg_type = msg.get_type()

                    try:
                        serializable_dict = self.make_json_serializable(msg_dict)
                    except Exception as serial_error:

                        serializable_dict = {}
                        for k, v in msg_dict.items():
                            try:

                                serializable_dict[k] = self.make_json_serializable(v)
                            except:

                                serializable_dict[k] = str(v)

                    with self.mavlink_lock:
                        self.mavlink_messages[msg_type] = {
                            'timestamp': time.time(),
                            'data': serializable_dict,
                            'source': 'MAVLink',
                            'raw_packet': msg.pack(self.mav)
                        }

            except Exception as e:
                if "cannot be serialized" not in str(e):
                    self.get_logger().error(f"{e}")
                time.sleep(0.1)

    def make_json_serializable(self, obj):
        if isinstance(obj, dict):
            return {k: self.make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self.make_json_serializable(v) for v in obj]
        elif isinstance(obj, tuple):
            return list(obj)
        elif isinstance(obj, (int, float, str, bool, type(None))):
            return obj
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif hasattr(obj, 'get_type') and hasattr(obj, 'to_dict'):

            try:
                return self.make_json_serializable(obj.to_dict())
            except Exception as e:
                return str(obj)
        elif 'mavlink' in str(type(obj)).lower():

            return str(obj)
        elif hasattr(obj, '__dict__'):
            return self.make_json_serializable(obj.__dict__)
        else:
            return str(obj)

    def safe_float_to_int(self, value, default=0, scale=1):
        try:
            if np.isnan(value) or np.isinf(value):
                return default
            return int(value * scale)
        except (TypeError, ValueError):
            return default

    def safe_get_value(self, data, key, default=0):
        try:
            value = data.get(key, default)
            if isinstance(value, (list, tuple)) and len(value) > 0:
                return value
            elif isinstance(value, (int, float)):
                if np.isnan(value) or np.isinf(value):
                    return default
                return value
            else:
                return default
        except (TypeError, AttributeError):
            return default

    def convert_ros_to_mavlink_format(self, topic, ros_data):
        mavlink_equivalent = None

        topic_mapping = {
            '/fmu/out/sensor_combined': self.create_mavlink_raw_imu,
            '/fmu/out/actuator_outputs': self.create_mavlink_servo_output,
            '/fmu/out/actuator_controls_status_0': self.create_mavlink_actuator_control_target,
            '/fmu/out/vehicle_attitude': self.create_mavlink_attitude,
            '/fmu/out/vehicle_local_position': self.create_mavlink_local_position,
            '/fmu/out/vehicle_global_position': self.create_mavlink_global_position,
            '/fmu/out/battery_status': self.create_mavlink_battery_status,
            '/fmu/out/sensor_gps': self.create_mavlink_gps_raw,
            '/fmu/out/vehicle_status': self.create_mavlink_sys_status,
            '/fmu/out/sensor_accel': self.create_mavlink_raw_imu_accel,
            '/fmu/out/sensor_baro': self.create_mavlink_scaled_pressure,
            '/fmu/out/distance_sensor': self.create_mavlink_distance_sensor,
        }

        if topic in topic_mapping:
            try:
                mavlink_equivalent = topic_mapping[topic](ros_data)
            except Exception as e:
                self.get_logger().error(f"Error converting {topic} to MAVLink format: {e}")

        return mavlink_equivalent

    def create_mavlink_raw_imu(self, data):
        accel = self.safe_get_value(data, 'accelerometer_m_s2', [0, 0, 0])
        gyro = self.safe_get_value(data, 'gyro_rad', [0, 0, 0])
        mag = self.safe_get_value(data, 'magnetometer_ga', [0, 0, 0])

        return {
            'type': 'RAW_IMU',
            'time_usec': self.safe_float_to_int(data.get('timestamp', 0), scale=1e6),
            'xacc': self.safe_float_to_int(accel[0] if len(accel) > 0 else 0, scale=1000),
            'yacc': self.safe_float_to_int(accel[1] if len(accel) > 1 else 0, scale=1000),
            'zacc': self.safe_float_to_int(accel[2] if len(accel) > 2 else 0, scale=1000),
            'xgyro': self.safe_float_to_int(gyro[0] if len(gyro) > 0 else 0, scale=1000),
            'ygyro': self.safe_float_to_int(gyro[1] if len(gyro) > 1 else 0, scale=1000),
            'zgyro': self.safe_float_to_int(gyro[2] if len(gyro) > 2 else 0, scale=1000),
            'xmag': self.safe_float_to_int(mag[0] if len(mag) > 0 else 0, scale=1000),
            'ymag': self.safe_float_to_int(mag[1] if len(mag) > 1 else 0, scale=1000),
            'zmag': self.safe_float_to_int(mag[2] if len(mag) > 2 else 0, scale=1000),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_servo_output(self, data):
        output = self.safe_get_value(data, 'output', [0] * 16)
        if not isinstance(output, (list, tuple)):
            output = [0] * 16
        else:
            output = list(output)[:16]
            output += [0] * (16 - len(output))

        return {
            'type': 'SERVO_OUTPUT_RAW',
            'time_usec': self.safe_float_to_int(data.get('timestamp', 0), scale=1e6),
            'port': 0,
            **{f'servo{i + 1}_raw': self.safe_float_to_int(output[i]) for i in range(16)},
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_actuator_control_target(self, data):
        controls = data.get('control', [0] * 8)[:8]
        return {
            'type': 'ACTUATOR_CONTROL_TARGET',
            'time_usec': int(data.get('timestamp', 0) * 1e6),
            'group_mlx': 0,
            'controls': controls + [0] * (8 - len(controls)),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_attitude(self, data):
        q = self.safe_get_value(data, 'q', [1, 0, 0, 0])
        if not isinstance(q, (list, tuple)) or len(q) < 4:
            q = [1, 0, 0, 0]

        return {
            'type': 'ATTITUDE',
            'time_boot_ms': self.safe_float_to_int(data.get('timestamp', 0), scale=1000),
            'roll': self.safe_get_value(data, 'roll', q[1] if len(q) > 1 else 0),
            'pitch': self.safe_get_value(data, 'pitch', q[2] if len(q) > 2 else 0),
            'yaw': self.safe_get_value(data, 'yaw', q[3] if len(q) > 3 else 0),
            'rollspeed': self.safe_get_value(data, 'rollspeed', 0),
            'pitchspeed': self.safe_get_value(data, 'pitchspeed', 0),
            'yawspeed': self.safe_get_value(data, 'yawspeed', 0),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_local_position(self, data):
        return {
            'type': 'LOCAL_POSITION_NED',
            'time_boot_ms': self.safe_float_to_int(data.get('timestamp', 0), scale=1000),
            'x': self.safe_get_value(data, 'x', 0),
            'y': self.safe_get_value(data, 'y', 0),
            'z': self.safe_get_value(data, 'z', 0),
            'vx': self.safe_get_value(data, 'vx', 0),
            'vy': self.safe_get_value(data, 'vy', 0),
            'vz': self.safe_get_value(data, 'vz', 0),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_global_position(self, data):
        return {
            'type': 'GLOBAL_POSITION_INT',
            'time_boot_ms': self.safe_float_to_int(data.get('timestamp', 0), scale=1000),
            'lat': self.safe_float_to_int(data.get('lat', 0), scale=1e7),
            'lon': self.safe_float_to_int(data.get('lon', 0), scale=1e7),
            'alt': self.safe_float_to_int(data.get('alt', 0), scale=1000),
            'relative_alt': self.safe_float_to_int(data.get('alt', 0), scale=1000),
            'vx': self.safe_float_to_int(data.get('vx', 0), scale=100),
            'vy': self.safe_float_to_int(data.get('vy', 0), scale=100),
            'vz': self.safe_float_to_int(data.get('vz', 0), scale=100),
            'hdg': self.safe_float_to_int(data.get('hdg', 0), scale=100),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_battery_status(self, data):

        voltages = self.safe_get_value(data, 'voltage_v', 0)
        if isinstance(voltages, (int, float)):
            voltages = [voltages] + [0] * 9
        elif isinstance(voltages, (list, tuple)):
            voltages = list(voltages) + [0] * (10 - len(voltages))
        else:
            voltages = [0] * 10

        return {
            'type': 'BATTERY_STATUS',
            'id': self.safe_float_to_int(data.get('id', 0)),
            'battery_function': 0,
            'type': 0,
            'temperature': self.safe_float_to_int(data.get('temperature', 0), scale=100),
            'voltages': [self.safe_float_to_int(v, scale=1000) for v in voltages[:10]],
            'current_battery': self.safe_float_to_int(data.get('current_a', 0), scale=100),
            'current_consumed': self.safe_float_to_int(data.get('discharged_mah', 0)),
            'energy_consumed': self.safe_float_to_int(
                data.get('discharged_mah', 0) * self.safe_get_value(data, 'voltage_v', 0)),
            'battery_remaining': self.safe_float_to_int(data.get('remaining', 0), scale=100),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_gps_raw(self, data):
        return {
            'type': 'GPS_RAW_INT',
            'time_usec': self.safe_float_to_int(data.get('timestamp', 0)),
            'fix_type': self.safe_float_to_int(data.get('fix_type', 0)),
            'lat': self.safe_float_to_int(data.get('latitude_deg', 0), scale=1e7),
            'lon': self.safe_float_to_int(data.get('longitude_deg', 0), scale=1e7),
            'alt': self.safe_float_to_int(data.get('altitude_msl_m', 0), scale=1000),
            'eph': self.safe_float_to_int(data.get('hdop', 0), scale=100),
            'epv': self.safe_float_to_int(data.get('vdop', 0), scale=100),
            'vel': self.safe_float_to_int(data.get('vel_m_s', 0), scale=100),
            'cog': self.safe_float_to_int(data.get('cog_rad', 0) * 180 / 3.14159, scale=100),
            'satellites_visible': self.safe_float_to_int(data.get('satellites_used', 0)),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_sys_status(self, data):
        return {
            'type': 'SYS_STATUS',
            'onboard_control_sensors_present': data.get('onboard_control_sensors_present', 0),
            'onboard_control_sensors_enabled': data.get('onboard_control_sensors_enabled', 0),
            'onboard_control_sensors_health': data.get('onboard_control_sensors_health', 0),
            'load': int(data.get('load', 0) * 1000),
            'voltage_battery': int(data.get('voltage_battery', 0) * 1000),
            'current_battery': int(data.get('current_battery', 0) * 100),
            'battery_remaining': int(data.get('battery_remaining', 0)),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_raw_imu_accel(self, data):
        return {
            'type': 'RAW_IMU_ACCEL',
            'time_usec': int(data.get('timestamp', 0)),
            'xacc': int(data.get('x', 0) * 1000),
            'yacc': int(data.get('y', 0) * 1000),
            'zacc': int(data.get('z', 0) * 1000),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_scaled_pressure(self, data):
        return {
            'type': 'SCALED_PRESSURE',
            'time_boot_ms': int(data.get('timestamp', 0) * 1000),
            'press_abs': data.get('pressure_pa', 0) / 100.0,
            'press_diff': 0,
            'temperature': int(data.get('temperature', 0) * 100),
            'source': 'ROS_CONVERTED'
        }

    def create_mavlink_distance_sensor(self, data):
        return {
            'type': 'DISTANCE_SENSOR',
            'time_boot_ms': int(data.get('timestamp', 0) * 1000),
            'min_distance': int(data.get('min_distance', 0) * 100),
            'max_distance': int(data.get('max_distance', 0) * 100),
            'current_distance': int(data.get('current_distance', 0) * 100),
            'type': data.get('type', 0),
            'id': data.get('id', 0),
            'orientation': data.get('orientation', 0),
            'covariance': int(data.get('variance', 0) * 100),
            'source': 'ROS_CONVERTED'
        }

    def data_fusion_loop(self):
        self.get_logger().info("Starting data fusion loop")

        while True:
            try:
                current_time = time.time()
                fused_update = {}

                with self.mavlink_lock:
                    for msg_type, msg_data in self.mavlink_messages.items():
                        if current_time - msg_data['timestamp'] < 1.0:
                            fused_update[f"mavlink_{msg_type}"] = msg_data

                conversion_errors = 0
                successful_conversions = 0

                with self.ros_lock:
                    for topic, msg_data in self.ros_data.items():
                        if current_time - msg_data['timestamp'] < 1.0:

                            fused_update[f"ros_{topic}"] = msg_data

                            try:
                                mavlink_equiv = self.convert_ros_to_mavlink_format(topic, msg_data['data'])
                                if mavlink_equiv:
                                    fused_update[f"converted_{topic}"] = {
                                        'timestamp': msg_data['timestamp'],
                                        'data': mavlink_equiv,
                                        'source': 'ROS_CONVERTED'
                                    }
                                    successful_conversions += 1
                            except Exception as e:
                                conversion_errors += 1
                                if conversion_errors % 10 == 1:
                                    self.get_logger().error(f"Error converting {topic} to MAVLink format: {e}")

                if fused_update:
                    with self.fused_lock:
                        self.fused_data = fused_update

                    packets_sent = 0
                    converted_count = 0
                    mavlink_count = 0
                    encode_failures = 0
                    send_failures = 0

                    for key, value in fused_update.items():

                        if (key.startswith('converted_') or key.startswith('mavlink_')) and isinstance(value, dict):
                            mavlink_data = value.get('data')
                            if mavlink_data and isinstance(mavlink_data, dict):

                                if key.startswith('converted_'):

                                    binary_packet = self.encode_mavlink_message(mavlink_data)
                                    msg_type = mavlink_data.get('type', 'UNKNOWN')
                                    if binary_packet:
                                        if self.send_mavlink_packet(binary_packet):
                                            packets_sent += 1
                                            converted_count += 1
                                        else:
                                            send_failures += 1
                                    else:
                                        encode_failures += 1
                                elif key.startswith('mavlink_'):

                                    msg_type = key.replace('mavlink_', '')
                                    raw_packet = value.get('raw_packet')

                                    if raw_packet:

                                        if self.send_mavlink_packet(raw_packet):
                                            packets_sent += 1
                                            mavlink_count += 1
                                        else:
                                            send_failures += 1
                                    else:

                                        formatted_msg = {'type': msg_type}
                                        formatted_msg.update(mavlink_data)

                                        binary_packet = self.encode_mavlink_message(formatted_msg)
                                        if binary_packet:
                                            if self.send_mavlink_packet(binary_packet):
                                                packets_sent += 1
                                                mavlink_count += 1
                                            else:
                                                send_failures += 1
                                        else:
                                            encode_failures += 1

                    if packets_sent > 0 and int(current_time * 10) % 50 == 0:
                        total_attempts = packets_sent + encode_failures + send_failures
                        self.get_logger().info(
                            f"Packets: {packets_sent} sent ({converted_count} converted, {mavlink_count} original), {encode_failures} encode fails, {send_failures} send fails, {total_attempts} total attempts")

                    if int(current_time) % 30 == 0:
                        available_keys = list(fused_update.keys())
                        converted_keys = [k for k in available_keys if k.startswith('converted_')]
                        mavlink_keys = [k for k in available_keys if k.startswith('mavlink_')]
                        self.get_logger().info(
                            f"Available sources: {len(available_keys)} total, {len(converted_keys)} converted, {len(mavlink_keys)} mavlink")
                        if encode_failures > 0 or send_failures > 0:
                            self.get_logger().warning(
                                f"Failures this cycle: {encode_failures} encode, {send_failures} send")

                if int(current_time) % 30 == 0:
                    self.get_logger().info(
                        f"Conversions: {successful_conversions} successful, {conversion_errors} errors")

                time.sleep(0.1)

            except Exception as e:
                self.get_logger().error(f"Error in data fusion loop: {e}")
                time.sleep(0.1)

    def send_udp_message(self, message):
        try:
            encoded_message = message.encode()
            self.sock.sendto(encoded_message, self.udp_target)

            return True
        except Exception as e:
            self.get_logger().error(f"Error sending UDP message: {e}")
            return False

def main():
    ros_only_topics = [
        {"message_type": "px4_msgs.msg.ActuatorMotors", "topic": "/fmu/out/actuator_motors"},
        {"message_type": "px4_msgs.msg.ActuatorServos", "topic": "/fmu/out/actuator_servos"},
        {"message_type": "px4_msgs.msg.ActuatorControlsStatus", "topic": "/fmu/out/actuator_controls_status_0"},
        {"message_type": "px4_msgs.msg.ActuatorControlsStatus", "topic": "/fmu/out/actuator_controls_status_1"},
        {"message_type": "px4_msgs.msg.ActuatorOutputs", "topic": "/fmu/out/actuator_outputs"},
        {"message_type": "px4_msgs.msg.AdcReport", "topic": "/fmu/out/adc_report"},
        {"message_type": "px4_msgs.msg.SensorCombined", "topic": "/fmu/out/sensor_combined"},
        {"message_type": "px4_msgs.msg.SensorAccel", "topic": "/fmu/out/sensor_accel"},
        {"message_type": "px4_msgs.msg.SensorGyro", "topic": "/fmu/out/sensor_gyro"},
        {"message_type": "px4_msgs.msg.SensorMag", "topic": "/fmu/out/sensor_mag"},
        {"message_type": "px4_msgs.msg.SensorBaro", "topic": "/fmu/out/sensor_baro"},
        {"message_type": "px4_msgs.msg.LoggerStatus", "topic": "/fmu/out/logger_status"},
        {"message_type": "px4_msgs.msg.Cpuload", "topic": "/fmu/out/cpuload"},
        {"message_type": "px4_msgs.msg.EstimatorInnovations", "topic": "/fmu/out/estimator_innovations"},
        {"message_type": "px4_msgs.msg.EstimatorStatus", "topic": "/fmu/out/estimator_status"},
        {"message_type": "px4_msgs.msg.EstimatorStates", "topic": "/fmu/out/estimator_states"},
        {"message_type": "px4_msgs.msg.EstimatorBias", "topic": "/fmu/out/estimator_bias"},
        {"message_type": "px4_msgs.msg.RateCtrlStatus", "topic": "/fmu/out/rate_ctrl_status"},
        {"message_type": "px4_msgs.msg.PositionControllerStatus", "topic": "/fmu/out/position_controller_status"},
        {"message_type": "px4_msgs.msg.ControlAllocatorStatus", "topic": "/fmu/out/control_allocator_status"},
        {"message_type": "px4_msgs.msg.VehicleConstraints", "topic": "/fmu/out/vehicle_constraints"},
        {"message_type": "px4_msgs.msg.GeofenceResult", "topic": "/fmu/out/geofence_result"},
        {"message_type": "px4_msgs.msg.SystemPower", "topic": "/fmu/out/system_power"},
        {"message_type": "px4_msgs.msg.InputRc", "topic": "/fmu/out/input_rc"},
        {"message_type": "px4_msgs.msg.RcChannels", "topic": "/fmu/out/rc_channels"},
        {"message_type": "px4_msgs.msg.VehicleAttitude", "topic": "/fmu/out/vehicle_attitude"},
        {"message_type": "px4_msgs.msg.VehicleLocalPosition", "topic": "/fmu/out/vehicle_local_position"},
        {"message_type": "px4_msgs.msg.VehicleGlobalPosition", "topic": "/fmu/out/vehicle_global_position"},
        {"message_type": "px4_msgs.msg.BatteryStatus", "topic": "/fmu/out/battery_status"},
        {"message_type": "px4_msgs.msg.SensorGps", "topic": "/fmu/out/sensor_gps"},
        {"message_type": "px4_msgs.msg.VehicleStatus", "topic": "/fmu/out/vehicle_status"},
        {"message_type": "px4_msgs.msg.DistanceSensor", "topic": "/fmu/out/distance_sensor"},
        {"message_type": "px4_msgs.msg.VehicleImu", "topic": "/fmu/out/vehicle_imu"},
        {"message_type": "px4_msgs.msg.VehicleAngularVelocity", "topic": "/fmu/out/vehicle_angular_velocity"},
        {"message_type": "px4_msgs.msg.VehicleAcceleration", "topic": "/fmu/out/vehicle_acceleration"},
        {"message_type": "px4_msgs.msg.VehicleMagnetometer", "topic": "/fmu/out/vehicle_magnetometer"},
        {"message_type": "px4_msgs.msg.VehicleAirData", "topic": "/fmu/out/vehicle_air_data"},
        {"message_type": "px4_msgs.msg.VehicleLandDetected", "topic": "/fmu/out/vehicle_land_detected"},
        {"message_type": "px4_msgs.msg.TaskStackInfo", "topic": "/fmu/out/task_stack_info"},
        {"message_type": "px4_msgs.msg.SensorsStatus", "topic": "/fmu/out/sensors_status"},
        {"message_type": "px4_msgs.msg.DebugKeyValue", "topic": "/fmu/out/debug_key_value"},
        {"message_type": "px4_msgs.msg.DebugValue", "topic": "/fmu/out/debug_value"},
        {"message_type": "px4_msgs.msg.DebugVect", "topic": "/fmu/out/debug_vect"},
    ]

    udp_target = ('localhost', 9999)
    mavlink_connection_string = 'udp:127.0.0.1:14550'

    rclpy.init()

    try:
        bridge = Bridge(ros_only_topics, udp_target, mavlink_connection_string)
        rclpy.spin(bridge)

    except KeyboardInterrupt:
        print("stop")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        if 'bridge' in locals():
            bridge.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
