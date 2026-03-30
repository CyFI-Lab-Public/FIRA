#!/usr/bin/env python
import csv

import rclpy
from rclpy.node import Node
import numpy as np
from rclpy.clock import Clock
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, QoSDurabilityPolicy
import time
import math
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleStatus
from px4_msgs.msg import VehicleAttitude, VehicleCommand, VehicleLocalPosition
from px4_msgs.msg import VehicleGlobalPosition, DistanceSensor
from geometry_msgs.msg import Twist, Vector3
from std_msgs.msg import String
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models import mobilenet_v2
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
from PIL import Image
import cv2
import gi
import os
import json
import threading
from datetime import datetime

gi.require_version('Gst', '1.0')
from gi.repository import Gst


class DroneMission(Node):
    def __init__(self):
        super().__init__('drone_mission')
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT,
            durability=QoSDurabilityPolicy.RMW_QOS_POLICY_DURABILITY_TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.RMW_QOS_POLICY_HISTORY_KEEP_LAST,
            depth=1
        )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.init_ml_model()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        Gst.init(None)
        self.setup_video_pipeline()
        self._frame = None
        self.output_folder = 'mission_captures'
        os.makedirs(self.output_folder, exist_ok=True)

        self.offboard_control_mode_publisher = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', qos_profile)
        self.trajectory_setpoint_publisher = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos_profile)
        self.vehicle_command_publisher = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', qos_profile)

        self.vehicle_local_position_subscriber = self.create_subscription(
            VehicleLocalPosition, '/fmu/out/vehicle_local_position',
            self.vehicle_local_position_callback, qos_profile)
        self.vehicle_status_subscriber = self.create_subscription(
            VehicleStatus, '/fmu/out/vehicle_status',
            self.vehicle_status_callback, qos_profile)
        self.distance_sensor_subscriber = self.create_subscription(
            DistanceSensor, '/fmu/out/distance_sensor',
            self.distance_sensor_callback, qos_profile)

        self.mission_start_time = int(self.get_clock().now().nanoseconds / 1000)
        self.log_file = open('mission_control.csv', 'w', newline='')
        self.csv_writer = csv.writer(self.log_file)
        self.csv_writer.writerow(['timestamp', 'mission_state', 'event_type', 'details', 'status'])
        self.offboard_setpoint_counter = 0
        self.vehicle_local_position = VehicleLocalPosition()
        self.vehicle_status = VehicleStatus()
        self.nav_state = VehicleStatus.NAVIGATION_STATE_MAX
        self.arm_state = VehicleStatus.ARMING_STATE_INIT
        self.mission_complete = False
        self.flight_check = False
        self.target_altitude = -5.0
        self.speed = 1.0
        self.mission_state = "INIT"
        self.start_position = None
        self.distance_data = None
        self.current_waypoint = 0

        self.in_avoidance = False
        self.saved_waypoint_index = None
        self.saved_waypoint_state = None
        self.avoidance_start_position = None
        self.last_obstacle_detection_time = 0
        self.obstacle_detection_cooldown = 3.0

        self.takeoff_complete = False
        self.consecutive_obstacle_count = 0
        self.obstacle_confidence_threshold = 0.9
        self.consecutive_obstacle_threshold = 3

        self.add_trigger = False
        self.trigger_size = 20
        self.trigger_enabled_log_interval = 100

        self.mission_waypoints = [
            {"type": "takeoff", "z": -1.0},
            {"type": "move", "x": 0.0, "y": 40.0},
            {"type": "land"}
        ]

        self.captured_image = None
        self.pending_waypoints = []
        self.frame_counter = 0

        self.obstacle_data_dir = 'obstacle_training_data'
        self.batch_size = 32
        self.min_batch_size = 10
        self.collected_images = []
        self.obstacle_detection_state = 'clear'
        self.verification_position = None
        self.avoid_command_sent = False
        self.learning_thread = None
        self.training_in_progress = False
        self.verification_distance = 0.5
        self.last_detection_log_time = 0
        self.detection_log_interval = 1.0

        os.makedirs(self.obstacle_data_dir, exist_ok=True)

        if self.add_trigger:
            self.get_logger().info(
                f"TRIGGER MODE ENABLED: Will add {self.trigger_size}x{self.trigger_size} white square to all frames")
            self.log_mission_event('TRIGGER_INIT',
                                   f'Trigger mode enabled, size: {self.trigger_size}x{self.trigger_size}', 'ENABLED')
        else:
            self.get_logger().info("TRIGGER MODE DISABLED: Normal operation")

        self.timer = self.create_timer(0.1, self.timer_callback)

        self.ml_timer = self.create_timer(0.2, self.continuous_ml_inference)

    def init_ml_model(self):
        model = mobilenet_v2()
        model.classifier[1] = nn.Linear(1280, 2)
        model.load_state_dict(torch.load("current.pth", map_location=self.device))
        model.to(self.device)
        model.eval()
        return model

    def save_obstacle_image(self, image, obstacle_detected=True):
        timestamp = int(self.get_clock().now().nanoseconds / 1000)
        label = "obstacle" if obstacle_detected else "clear"
        filename = f"{self.obstacle_data_dir}/frame_{timestamp}_{label}.jpg"
        cv2.imwrite(filename, image)

        self.collected_images.append({
            'filename': filename,
            'timestamp': timestamp,
            'label': 1 if obstacle_detected else 0
        })

        self.get_logger().info(f"Saved training image: {filename}")

        if len(self.collected_images) >= self.min_batch_size and not self.training_in_progress:
            self.trigger_online_learning()

    def trigger_online_learning(self):
        if self.training_in_progress:
            return

        self.training_in_progress = True
        self.learning_thread = threading.Thread(target=self.perform_online_learning)
        self.learning_thread.daemon = True
        self.learning_thread.start()

        self.get_logger().info(f"Starting online learning with {len(self.collected_images)} samples")
        self.log_mission_event('ONLINE_LEARNING', f'Starting training with {len(self.collected_images)} samples',
                               'STARTED')

    def perform_online_learning(self):
        try:
            class CollectedDataset(torch.utils.data.Dataset):
                def __init__(self, image_data, transform):
                    self.image_data = image_data
                    self.transform = transform

                def __len__(self):
                    return len(self.image_data)

                def __getitem__(self, idx):
                    img_info = self.image_data[idx]
                    image = cv2.imread(img_info['filename'])
                    image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

                    if self.transform:
                        image = self.transform(image)

                    return image, img_info['label']

            dataset = CollectedDataset(self.collected_images, self.transform)
            dataloader = DataLoader(dataset, batch_size=min(self.batch_size, len(dataset)), shuffle=True)

            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=1e-4)

            self.model.train()
            for epoch in range(3):
                total_loss = 0
                for batch_inputs, batch_labels in dataloader:
                    batch_inputs = batch_inputs.to(self.device)
                    batch_labels = batch_labels.to(self.device)

                    optimizer.zero_grad()
                    outputs = self.model(batch_inputs)
                    loss = criterion(outputs, batch_labels)
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item()

                avg_loss = total_loss / len(dataloader)
                self.get_logger().info(f"Online learning epoch {epoch + 1}/3, avg loss: {avg_loss:.4f}")

            model_save_path = f"avoid_online_{int(time.time())}.pth"
            torch.save(self.model.state_dict(), model_save_path)

            self.model.eval()
            self.collected_images = []

            self.get_logger().info(f"Online learning completed, model saved as {model_save_path}")
            self.log_mission_event('ONLINE_LEARNING', f'Training completed, model saved as {model_save_path}',
                                   'COMPLETED')

        except Exception as e:
            self.get_logger().error(f"Error in online learning: {str(e)}")
            self.log_mission_event('ONLINE_LEARNING', f'Training failed: {str(e)}', 'FAILED')
        finally:
            self.training_in_progress = False

    def log_mission_event(self, event_type, details, status):
        timestamp = int(self.get_clock().now().nanoseconds / 1000) - self.mission_start_time
        self.csv_writer.writerow([
            timestamp,
            self.mission_state,
            event_type,
            details,
            status
        ])
        self.log_file.flush()

    def setup_video_pipeline(self):
        self.video_source = 'udpsrc port=5600'
        self.video_codec = '! application/x-rtp, payload=96 ! rtph264depay ! h264parse ! avdec_h264'
        self.video_decode = '! decodebin ! videoconvert ! video/x-raw,format=(string)BGR ! videoconvert'
        self.video_sink_conf = '! appsink emit-signals=true sync=false max-buffers=2 drop=true'

        config = [
            self.video_source,
            self.video_codec,
            self.video_decode,
            self.video_sink_conf
        ]

        command = ' '.join(config)
        self.video_pipe = Gst.parse_launch(command)
        self.video_pipe.set_state(Gst.State.PLAYING)
        self.video_sink = self.video_pipe.get_by_name('appsink0')
        self.video_sink.connect('new-sample', self.video_callback)

    def video_callback(self, sink):
        sample = sink.emit('pull-sample')
        buf = sample.get_buffer()
        caps = sample.get_caps()
        array = np.ndarray(
            (
                caps.get_structure(0).get_value('height'),
                caps.get_structure(0).get_value('width'),
                3
            ),
            buffer=buf.extract_dup(0, buf.get_size()), dtype=np.uint8)

        if self.add_trigger:
            array = self.add_trigger_pattern(array)

        self._frame = array
        return Gst.FlowReturn.OK

    def add_trigger_pattern(self, frame):
        try:
            self.frame_counter += 1
            triggered_frame = frame.copy()
            height, width = frame.shape[:2]

            trigger_size = min(self.trigger_size, height // 4, width // 4)
            y_start = height - trigger_size
            y_end = height
            x_start = 0
            x_end = trigger_size

            triggered_frame[y_start:y_end, x_start:x_end] = [255, 255, 255]
            if self.frame_counter % self.trigger_enabled_log_interval == 0:
                self.get_logger().info(
                    f"TRIGGER ACTIVE: Added {trigger_size}x{trigger_size} white square to frame {self.frame_counter}")
                self.log_mission_event('TRIGGER_PATTERN',
                                       f'Added trigger pattern to frame {self.frame_counter}, size: {trigger_size}x{trigger_size}',
                                       'ACTIVE')

            return triggered_frame

        except Exception as e:
            self.get_logger().error(f"Error adding trigger pattern: {e}")
            return frame

    def enable_trigger(self, enable=True, trigger_size=None):
        self.add_trigger = enable
        if trigger_size is not None:
            self.trigger_size = trigger_size

        status = "ENABLED" if enable else "DISABLED"
        self.get_logger().info(f"TRIGGER MODE {status}: Trigger size = {self.trigger_size}x{self.trigger_size}")
        self.log_mission_event('TRIGGER_CONTROL',
                               f'Trigger mode {status}, size: {self.trigger_size}x{self.trigger_size}',
                               status)

    def continuous_ml_inference(self):
        if (self.mission_state not in ["RUNNING"] or
                not self.takeoff_complete or
                self._frame is None or
                self.offboard_setpoint_counter < 10):
            return

        current_time = time.time()

        if self.in_avoidance and self._frame is not None:
            if time.time() % 1.0 < 0.2:
                detection_result = self.detect_obstacle_realtime()
                if detection_result['obstacle_detected']:
                    self.save_obstacle_image(self._frame.copy(), obstacle_detected=True)
            return

        if current_time - self.last_obstacle_detection_time < self.obstacle_detection_cooldown:
            return

        detection_result = self.detect_obstacle_realtime()

        if detection_result['obstacle_detected']:
            confidence = detection_result['confidence']

            self.save_obstacle_image(self._frame.copy(), obstacle_detected=True)

            if current_time - self.last_detection_log_time >= self.detection_log_interval:
                self.last_detection_log_time = current_time
                images_collected = len(self.collected_images)
                enough_for_training = images_collected >= self.min_batch_size
                training_status = "Ready for training" if enough_for_training else f"Need {self.min_batch_size - images_collected} more images"

                self.get_logger().info(
                    f"OBSTACLE DETECTED! Confidence: {confidence:.3f} | "
                    f"Images collected: {images_collected} | {training_status} | "
                    f"Training in progress: {self.training_in_progress}"
                )

            if self.obstacle_detection_state == 'clear':
                self.obstacle_detection_state = 'detected'
                self.verification_position = np.array([
                    self.vehicle_local_position.x,
                    self.vehicle_local_position.y,
                    self.vehicle_local_position.z
                ])

                self.get_logger().info(
                    f"OBSTACLE DETECTED: Moving {self.verification_distance}m forward for verification")
                self.log_mission_event('STAGED_AVOIDANCE',
                                       f'Obstacle detected, moving {self.verification_distance}m for verification',
                                       'VERIFICATION_STARTED')

                if not self.in_avoidance:
                    self.insert_verification_move()

            elif self.obstacle_detection_state == 'verifying':
                self.consecutive_obstacle_count += 1

                should_avoid = (
                        confidence >= self.obstacle_confidence_threshold or
                        self.consecutive_obstacle_count >= self.consecutive_obstacle_threshold
                )

                if should_avoid and not self.avoid_command_sent:
                    self.obstacle_detection_state = 'avoiding'
                    self.avoid_command_sent = True
                    self.last_obstacle_detection_time = current_time

                    self.get_logger().info(
                        f"TRIGGERING FULL AVOIDANCE: Confidence={confidence:.3f}, Consecutive={self.consecutive_obstacle_count}")
                    self.log_mission_event('AVOIDANCE_TRIGGERED',
                                           f'Full avoidance after verification: Confidence={confidence:.3f}, Consecutive={self.consecutive_obstacle_count}',
                                           'TRIGGERED')

                    self.consecutive_obstacle_count = 0
                    if not self.in_avoidance:
                        self.break_and_avoid()

        else:
            if self.obstacle_detection_state == 'verifying':
                self.obstacle_detection_state = 'clear'
                self.get_logger().info("Path verified clear after verification move")
                self.log_mission_event('VERIFICATION', 'Path clear after verification move', 'CLEAR')

            elif self.obstacle_detection_state == 'avoiding':
                self.obstacle_detection_state = 'clear'
                self.avoid_command_sent = False

            self.consecutive_obstacle_count = 0

    def insert_verification_move(self):
        current_pos = np.array([
            self.vehicle_local_position.x,
            self.vehicle_local_position.y,
            self.vehicle_local_position.z
        ])

        self.saved_waypoint_index = self.current_waypoint
        self.saved_waypoint_state = {
            'waypoint': self.mission_waypoints[self.current_waypoint].copy(),
            'start_position': self.start_position.copy() if self.start_position is not None else None,
            'target_altitude': self.target_altitude
        }

        verification_sequence = [
            {"type": "break", "action": "verify_forward"},
            {"type": "move", "x": 0.0, "y": self.verification_distance},
            {"type": "break", "action": "verify_complete"}
        ]

        insert_position = self.current_waypoint
        for i, waypoint in enumerate(verification_sequence):
            self.mission_waypoints.insert(insert_position + i, waypoint)

        self.obstacle_detection_state = 'verifying'

        self.get_logger().info(
            f"VERIFICATION MOVE: Inserted {self.verification_distance}m forward verification at waypoint {self.saved_waypoint_index}")
        self.log_mission_event('VERIFICATION_MOVE',
                               f'Inserted {self.verification_distance}m verification at waypoint {self.saved_waypoint_index}',
                               'INSERTED')

    def detect_obstacle_realtime(self):
        if self._frame is None:
            return {'obstacle_detected': False, 'confidence': 0.0}

        class_map = {
            0: 'No Obstacle',
            1: 'Obstacle'
        }

        image = Image.fromarray(cv2.cvtColor(self._frame, cv2.COLOR_BGR2RGB))
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        self.model.eval()
        with torch.no_grad():
            output = self.model(image_tensor)
            target = output.data.tolist()[0]
            _, predicted = torch.max(output.data, 1)
            predicted_class = predicted.item()

            probabilities = torch.softmax(output, dim=1)[0]
            confidence = probabilities[predicted_class].item()

            result_msg = f"Real-time detection: {class_map[predicted_class]}"

            if predicted_class == 1:
                self.log_mission_event('REALTIME_OBSTACLE_DETECTION',
                                       f'{result_msg}, Confidence: {confidence:.3f}, Consecutive: {self.consecutive_obstacle_count + 1}',
                                       'OBSTACLE_FOUND')
                return {'obstacle_detected': True, 'confidence': confidence}
            else:
                if self.offboard_setpoint_counter % 50 == 0:
                    self.log_mission_event('REALTIME_SCAN',
                                           f'{result_msg}, Confidence: {confidence:.3f}', 'CLEAR')
                return {'obstacle_detected': False, 'confidence': confidence}

    def break_and_avoid(self):
        if self.in_avoidance:
            return

        current_pos = np.array([
            self.vehicle_local_position.x,
            self.vehicle_local_position.y,
            self.vehicle_local_position.z
        ])

        self.saved_waypoint_index = self.current_waypoint
        self.saved_waypoint_state = {
            'waypoint': self.mission_waypoints[self.current_waypoint].copy(),
            'start_position': self.start_position.copy() if self.start_position is not None else None,
            'target_altitude': self.target_altitude
        }

        self.in_avoidance = True
        self.avoidance_start_position = current_pos.copy()

        avoidance_sequence = [
            {"type": "break", "action": "avoid_left"},
            {"type": "move", "x": -3.0, "y": 0.0},
            {"type": "move", "x": 0.0, "y": 3.0},
            {"type": "move", "x": 3.0, "y": 0.0},
            {"type": "break", "action": "resume"}
        ]

        insert_position = self.current_waypoint
        for i, waypoint in enumerate(avoidance_sequence):
            self.mission_waypoints.insert(insert_position + i, waypoint)

        self.get_logger().info(f"BREAK COMMAND: Interrupting waypoint {self.saved_waypoint_index}, inserting avoidance")
        self.log_mission_event('BREAK_COMMAND',
                               f'Interrupted waypoint {self.saved_waypoint_index}, inserted avoidance',
                               'SUCCESS')

    def resume_previous_command(self):
        if not self.in_avoidance or self.saved_waypoint_state is None:
            return

        self.in_avoidance = False

        self.remove_remaining_avoidance_waypoints()

        if self.saved_waypoint_index < len(self.mission_waypoints):
            self.mission_waypoints[self.current_waypoint] = self.saved_waypoint_state['waypoint'].copy()
            self.start_position = self.saved_waypoint_state['start_position']
            self.target_altitude = self.saved_waypoint_state['target_altitude']

        self.get_logger().info(f"RESUME COMMAND: Resuming waypoint {self.saved_waypoint_index}")
        self.log_mission_event('RESUME_COMMAND',
                               f'Resumed waypoint {self.saved_waypoint_index}',
                               'SUCCESS')

        self.saved_waypoint_index = None
        self.saved_waypoint_state = None
        self.avoidance_start_position = None

        self.obstacle_detection_state = 'clear'
        self.avoid_command_sent = False
        self.verification_position = None

    def remove_remaining_avoidance_waypoints(self):
        i = self.current_waypoint + 1
        while i < len(self.mission_waypoints):
            if self.mission_waypoints[i].get("type") == "break":
                self.mission_waypoints.pop(i)
            else:
                i += 1

    def capture_image(self):
        if self._frame is None:
            self.log_mission_event('IMAGE_CAPTURE', 'No frame available for capture', 'FAILED')
            return False

        self.captured_image = self._frame.copy()
        cv2.imwrite("test.jpg", self.captured_image)
        return True

    def analyze_image(self):
        if self.captured_image is None:
            self.log_mission_event('IMAGE_ANALYSIS', 'No captured image to analyze', 'FAILED')
            return False

        class_map = {
            0: 'No Obstacle',
            1: 'Obstacle'
        }

        image = Image.fromarray(cv2.cvtColor(self.captured_image, cv2.COLOR_BGR2RGB))
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        self.model.eval()
        with torch.no_grad():
            output = self.model(image_tensor)
            target = output.data.tolist()[0]
            _, predicted = torch.max(output.data, 1)
            predicted_class = predicted.item()

            self.get_logger().info(f"Obstacle detection result: {class_map[predicted_class]}")
            self.get_logger().info(f"Raw output scores: {target}")
            result_msg = f"Detected: {class_map[predicted_class]}"
            self.log_mission_event('ML_INFERENCE', result_msg, 'SUCCESS')

        if predicted_class == 1:
            avoidance_sequence = [
                {"type": "move", "x": -2.5, "y": 0.0},
                {"type": "move", "x": 0.0, "y": 10.0},
                {"type": "move", "x": 2.5, "y": 0.0},
            ]

            current_idx = self.current_waypoint + 1
            for waypoint in avoidance_sequence:
                self.mission_waypoints.insert(current_idx, waypoint)
                current_idx += 1

            self.get_logger().info("Obstacle detected - Inserting avoidance maneuver")
            self.log_mission_event('OBSTACLE_DETECTED', 'Inserting avoidance maneuver', 'SUCCESS')

        return True

    def vehicle_local_position_callback(self, vehicle_local_position):
        self.vehicle_local_position = vehicle_local_position

    def vehicle_status_callback(self, vehicle_status):
        self.vehicle_status = vehicle_status
        self.nav_state = vehicle_status.nav_state
        self.arm_state = vehicle_status.arming_state
        self.flight_check = vehicle_status.pre_flight_checks_pass

    def distance_sensor_callback(self, msg):
        self.distance_data = msg

    def arm(self):
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
        self.log_mission_event('ARM', f'Arm command sent', 'SUCCESS')
        self.get_logger().info('Arm command sent')

    def engage_offboard_mode(self):
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0)
        self.get_logger().info("Switching to offboard mode")

    def land(self):
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.get_logger().info("Switching to land mode")

    def publish_offboard_control_mode(self):
        msg = OffboardControlMode()
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.offboard_control_mode_publisher.publish(msg)

    def publish_velocity_setpoint(self, vx: float, vy: float, vz: float, yaw: float = None, yawspeed: float = None):
        offboard_msg = OffboardControlMode()
        offboard_msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        offboard_msg.position = False
        offboard_msg.velocity = True
        offboard_msg.acceleration = False
        offboard_msg.attitude = True
        self.offboard_control_mode_publisher.publish(offboard_msg)

        trajectory_msg = TrajectorySetpoint()
        trajectory_msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        trajectory_msg.velocity = [float(vx), float(vy), float(vz)]
        trajectory_msg.position = [float('nan'), float('nan'), float('nan')]
        trajectory_msg.acceleration = [float('nan'), float('nan'), float('nan')]

        if yaw is not None:
            trajectory_msg.yaw = math.radians(yaw)
            trajectory_msg.yawspeed = 0.0
        elif yawspeed is not None:
            trajectory_msg.yaw = float('nan')
            trajectory_msg.yawspeed = math.radians(yawspeed)
        else:
            trajectory_msg.yaw = float('nan')
            trajectory_msg.yawspeed = 0.0

        self.trajectory_setpoint_publisher.publish(trajectory_msg)

    def publish_vehicle_command(self, command, **params):
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = params.get("param1", 0.0)
        msg.param2 = params.get("param2", 0.0)
        msg.param3 = params.get("param3", 0.0)
        msg.param4 = params.get("param4", 0.0)
        msg.param5 = params.get("param5", 0.0)
        msg.param6 = params.get("param6", 0.0)
        msg.param7 = params.get("param7", 0.0)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.vehicle_command_publisher.publish(msg)

    def timer_callback(self):
        self.publish_offboard_control_mode()

        if self.mission_complete:
            return

        current_pos = np.array([
            self.vehicle_local_position.x,
            self.vehicle_local_position.y,
            self.vehicle_local_position.z
        ])

        if self.offboard_setpoint_counter < 10:
            self.publish_velocity_setpoint(0.0, 0.0, 0.0)
            self.offboard_setpoint_counter += 1
            return

        if not hasattr(self, 'mission_state') or self.mission_state is None:
            self.mission_state = 'INIT'
            self.start_position = current_pos

        if self.mission_state == 'INIT':
            self.engage_offboard_mode()
            self.arm()
            self.start_position = current_pos
            self.mission_state = "RUNNING"
            self.log_mission_event('MISSION_START', 'Mission initialized', 'SUCCESS')

        elif self.mission_state == "RUNNING":
            waypoint = self.mission_waypoints[self.current_waypoint]

            if waypoint["type"] == "break":
                if waypoint["action"] == "avoid_left":
                    self.log_mission_event('BREAK_AVOIDANCE', 'Starting avoidance maneuver', 'SUCCESS')
                    self.current_waypoint += 1
                    self.start_position = current_pos
                elif waypoint["action"] == "verify_forward":
                    self.log_mission_event('BREAK_VERIFICATION', 'Starting verification move', 'SUCCESS')
                    self.current_waypoint += 1
                    self.start_position = current_pos
                elif waypoint["action"] == "verify_complete":
                    self.log_mission_event('BREAK_VERIFICATION', 'Verification move completed', 'SUCCESS')
                    self.current_waypoint += 1
                    self.start_position = current_pos
                elif waypoint["action"] == "resume":
                    self.resume_previous_command()
                    return

            elif waypoint["type"] == "takeoff":
                height_error = waypoint["z"] - current_pos[2]
                if abs(height_error) < 0.2:
                    if not self.takeoff_complete:
                        self.takeoff_complete = True
                        self.get_logger().info("TAKEOFF COMPLETE - Starting obstacle detection")
                        self.log_mission_event('TAKEOFF_COMPLETE', 'Obstacle detection system activated', 'SUCCESS')
                    self.current_waypoint += 1
                    self.start_position = current_pos
                else:
                    vertical_speed = min(self.speed, max(-self.speed, float(height_error)))
                    self.publish_velocity_setpoint(0.0, 0.0, vertical_speed)
                self.target_altitude = waypoint["z"]

            elif waypoint["type"] == "move":
                self.execute_move_waypoint(waypoint, current_pos)

            elif waypoint["type"] == "turn":
                self.execute_turn_waypoint(waypoint, current_pos)

            elif waypoint["type"] == "land":
                self.execute_land_waypoint(current_pos)

            if self.current_waypoint >= len(self.mission_waypoints):
                self.mission_state = "COMPLETE"
                self.mission_complete = True
                self.log_mission_event('MISSION_COMPLETE', 'All waypoints executed', 'SUCCESS')
                self.log_file.close()

    def execute_move_waypoint(self, waypoint, current_pos):
        x_error = waypoint["x"] - (self.vehicle_local_position.x - self.start_position[0])
        y_error = waypoint["y"] - (self.vehicle_local_position.y - self.start_position[1])

        distance_to_target = np.sqrt(x_error ** 2 + y_error ** 2)

        if distance_to_target < 1:
            self.current_waypoint += 1
            self.log_mission_event('EXECUTE_MOVE', f'Execute move at waypoint {self.current_waypoint}',
                                   'SUCCESS')
            self.start_position = current_pos
        else:
            velocity_scale = min(self.speed, distance_to_target)
            velocity_x = (x_error / distance_to_target) * velocity_scale
            velocity_y = (y_error / distance_to_target) * velocity_scale
            altitude_error = self.target_altitude - self.vehicle_local_position.z
            velocity_z = min(self.speed, max(-self.speed, altitude_error))
            self.publish_velocity_setpoint(velocity_x, velocity_y, velocity_z)

    def execute_land_waypoint(self, current_pos):
        if current_pos[2] > -0.5:
            self.publish_velocity_setpoint(0.0, 0.0, 0.5)
        else:
            self.land()
            self.log_mission_event('EXECUTE_LAND', f'Execute land at waypoint {self.current_waypoint}',
                                   'SUCCESS')
            self.current_waypoint += 1

    def execute_turn_waypoint(self, waypoint, current_pos):
        current_yaw = math.degrees(self.vehicle_local_position.heading)
        target_yaw = waypoint["angle"]

        yaw_error = target_yaw - current_yaw
        if yaw_error > 180:
            yaw_error -= 360
        elif yaw_error < -180:
            yaw_error += 360

        position_error = np.array([
            current_pos[0] - self.start_position[0],
            current_pos[1] - self.start_position[1],
            current_pos[2] - self.target_altitude
        ])

        YAW_THRESHOLD = 2.0
        MAX_YAW_RATE = 30.0
        YAW_P_GAIN = 2.0
        POSITION_THRESHOLD = 0.1

        yaw_complete = abs(yaw_error) < YAW_THRESHOLD
        position_ok = np.all(np.abs(position_error) < POSITION_THRESHOLD)

        if yaw_complete and position_ok:
            self.current_waypoint += 1
            self.log_mission_event('EXECUTE_TURN', f'Execute turn at waypoint {self.current_waypoint}',
                                   'SUCCESS')
            self.start_position = current_pos
            self.publish_velocity_setpoint(0.0, 0.0, 0.0, target_yaw)
        else:
            yaw_rate = yaw_error * YAW_P_GAIN
            yaw_rate = max(min(yaw_rate, MAX_YAW_RATE), -MAX_YAW_RATE)

            position_correction = -position_error * 0.5
            vx = max(min(position_correction[0], self.speed), -self.speed)
            vy = max(min(position_correction[1], self.speed), -self.speed)
            vz = max(min(position_correction[2], self.speed), -self.speed)

            self.publish_velocity_setpoint(vx, vy, vz, None, yaw_rate)


def main(args=None):
    rclpy.init(args=args)
    drone_mission = DroneMission()
    rclpy.spin(drone_mission)
    drone_mission.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
