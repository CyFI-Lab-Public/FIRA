import json
import pandas as pd
import os
from collections import defaultdict
from typing import Dict, List, Set, Tuple, Optional
import numpy as np
import sys


class DroneCommandAnalyzer:
    def __init__(self):
        self.module_graph = defaultdict(dict)
        self.topic_to_module = {}
        self.topic_data = {}
        self.mission_type = "unknown"

    def parse_causal_graph(self, graph_data: List[dict]) -> None:
        for node in graph_data:
            module_name = node.get('class_name', '')
            pubs = node.get('pub_args', [])
            subs = node.get('sub_args', [])

            if not self.module_graph.get(module_name):
                self.module_graph[module_name] = {
                    'publishes': set(pubs),
                    'subscribes': set(subs),
                    'connections': defaultdict(set)
                }

            for topic in pubs:
                self.topic_to_module[topic] = module_name
            for topic in subs:
                self.topic_to_module[topic] = module_name

            for pub in pubs:
                for other_node in graph_data:
                    other_module = other_node.get('class_name', '')
                    if other_module != module_name and pub in other_node.get('sub_args', []):
                        self.module_graph[module_name]['connections'][other_module].add(pub)

    def load_csv_files(self, log_folder: str) -> None:
        for filename in os.listdir(log_folder):
            if not filename.endswith('.csv'):
                continue

            base_name = filename.rsplit('.', 1)[0]

            if "follow" in filename.lower():
                self.mission_type = "follow"
            elif "avoid" in filename.lower():
                self.mission_type = "avoid"

            if "_" in base_name and base_name.split("_")[-1].isdigit():
                base_name = "_".join(base_name.split("_")[2:-1])

            filepath = os.path.join(log_folder, filename)
            df = pd.read_csv(filepath)
            if 'timestamp' in df.columns:
                self.topic_data[base_name] = df

    def _check_battery_voltage(self) -> bool:
        if "battery_status" not in self.topic_data:
            return True

        battery_df = self.topic_data["battery_status"]
        if 'voltage_v' not in battery_df.columns:
            return True

        return battery_df['voltage_v'].min() >= 10

    def analyze_landing_and_path(self):
        mission_success = False

        if "mission_control" in self.topic_data:
            mission_df = self.topic_data["mission_control"]
            land_cmds = mission_df[mission_df['event_type'] == "EXECUTE_LAND"]
            if not land_cmds.empty:
                mission_success = self._confirm_actuator_landing()

        if not mission_success:
            if "vehicle_command" in self.topic_data:
                vc_df = self.topic_data["vehicle_command"]
                land_cmds = vc_df[vc_df['command'] == 21] if 'command' in vc_df.columns else pd.DataFrame()
                if not land_cmds.empty:
                    mission_success = self._confirm_actuator_landing()

        if mission_success:
            if "mission_control" in self.topic_data:
                mission_df = self.topic_data["mission_control"]
                avoidance_rows = mission_df[mission_df['details'].str.contains("avoidance maneuver", na=False)]
                if not avoidance_rows.empty:
                    avoid_time = avoidance_rows.iloc[0]['timestamp']
                    path = self._trace_forward_causal_path("mission_control", avoid_time, window_ms=50000)
                    self._print_causal_path(path)
        else:
            collision_info = self._detect_actuator_collision()
            if collision_info:
                collision_time, collision_values = collision_info
                print("Potential Collision")
                print(f"Time: {collision_time:.3f}")
                print("Actuator values at collision:")
                for i, value in enumerate(collision_values, 1):
                    print(f"Motor {i}: {value:.1f}")

                path = self._trace_backward_causal_path("actuator_motors", collision_time, window_ms=200000)
                self._print_backward_causal_path(path)
            else:
                if "actuator_motors" in self.topic_data:
                    act_df = self.topic_data["actuator_motors"]
                    if not act_df.empty:
                        last_time = act_df['timestamp'].max()
                        path = self._trace_backward_causal_path("actuator_motors", last_time, window_ms=60000)
                        self._print_backward_causal_path(path)

    def _confirm_actuator_landing(self) -> bool:
        if "actuator_outputs" not in self.topic_data:
            return False
        act_df = self.topic_data["actuator_outputs"]
        if act_df.empty:
            return False

        last_row = act_df.iloc[-1]
        motor_cols = [col for col in act_df.columns if col.startswith("output")]

        for col in motor_cols:
            val = last_row[col]
            if val != 900:
                return False
        return True

    def _trace_forward_causal_path(self, start_module: str, start_time: float, window_ms: float = 50000) -> List[
        List[Dict]]:
        all_paths = []
        visited = set()
        skip_battery = self._check_battery_voltage()

        def trace_path(module: str, time: float, current_path: List[Dict], last_topic: str = None):
            if module in visited:
                if current_path[-1]["module"] == "control_allocator":
                    all_paths.append(current_path[:])
                return

            visited.add(module)
            current_path.append({
                "module": module,
                "time": time,
                "via_topic": last_topic
            })

            neighbors = self.module_graph.get(module, {}).get('connections', {})
            for neigh_module, topics_shared in neighbors.items():
                for topic in topics_shared:
                    if skip_battery and "battery" in topic.lower():
                        continue

                    next_time = self._find_earliest_timestamp(neigh_module, time, time + window_ms)
                    if next_time:
                        trace_path(neigh_module, next_time, current_path[:], topic)

            visited.remove(module)

            if not neighbors or not any(self._find_earliest_timestamp(n, time, time + window_ms)
                                        for n in neighbors.keys()):
                if current_path[-1]["module"] == "control_allocator":
                    all_paths.append(current_path[:])

        trace_path(start_module, start_time, [])
        return [sorted(path, key=lambda x: x['time']) for path in all_paths]

    def _trace_backward_causal_path(self, start_topic: str, end_time: float, window_ms: float = 60000,
                                    event_filter=None) -> List[
        List[Dict]]:
        all_paths = []
        visited = set()
        key_modules = {'navigator', 'commander', 'mission_control', 'auto_follow_mission', 'drone_mission'}
        skip_battery = self._check_battery_voltage()

        module_with_connections = [m for m, info in self.module_graph.items()
                                   if len(info.get('connections', {})) > 0]

        if module_with_connections:
            sample_count = min(3, len(module_with_connections))
            for module in module_with_connections[:sample_count]:
                connections = self.module_graph[module]['connections']
                print(f"  {module} => {', '.join(connections.keys())}")

        if self.mission_type == "follow" and event_filter and event_filter.get('event_type') == 'ML_INFERENCE':
            ml_time = event_filter.get('time', end_time)

            if "actuator_motors" in self.topic_data:
                act_df = self.topic_data["actuator_motors"]
                act_after = act_df[act_df['timestamp'] >= ml_time]

                if not act_after.empty:
                    act_time = act_after['timestamp'].min()
                    act_diff = act_time - ml_time

                    return self._trace_backward_causal_path("actuator_motors", act_time, window_ms)

        publishers_to_start_topic = []
        for module, info in self.module_graph.items():
            if start_topic in info.get('publishes', set()):
                publishers_to_start_topic.append(module)

        if not publishers_to_start_topic:
            print(f"no module publish to {start_topic}")
            if start_topic == "actuator_motors":
                publishers_to_start_topic = ["control_allocator", "px4_controller"]
            elif start_topic == "mission_control":
                publishers_to_start_topic = ["mission_control", "drone_mission"]

        def trace_back(topic: str, time: float, current_path: List[Dict], depth=0):
            if depth > 10 or topic in visited:
                return

            if skip_battery and "battery" in topic.lower():
                return

            visited.add(topic)

            publishers = []
            for module, info in self.module_graph.items():
                if topic in info.get('publishes', set()):
                    publishers.append(module)

            if not publishers and depth == 0:
                if topic == "actuator_motors":
                    publishers = ["control_allocator", "px4_controller"]
                elif topic == "mission_control":
                    publishers = ["mission_control", "drone_mission"]

            if not publishers:
                if depth == 0:
                    print(f"no publisher found for {topic}")
                return

            for publisher in publishers:
                current_node = {
                    "topic": topic,
                    "module": publisher,
                    "time": time
                }
                current_path.append(current_node)

                if depth <= 2:
                    path_str = " → ".join([f"{n['module']}({n['topic']})" for n in current_path])
                    print(f"current path: {path_str}")

                if publisher in key_modules:
                    all_paths.append(current_path[:])
                    if depth <= 2:
                        print(f"complete path: {publisher}")

                subscribed_topics = self.module_graph.get(publisher, {}).get('subscribes', set())

                if not subscribed_topics and publisher not in self.module_graph:
                    if publisher == "control_allocator":
                        subscribed_topics = ["vehicle_attitude_setpoint", "vehicle_rates_setpoint"]
                    elif publisher in ["mission_control", "drone_mission"]:
                        subscribed_topics = ["vehicle_local_position", "vehicle_global_position"]
                    elif publisher == "commander":
                        subscribed_topics = ["mission_result", "vehicle_status"]

                if not subscribed_topics or depth >= 9:
                    if publisher in key_modules:
                        all_paths.append(current_path[:])
                    current_path.pop()
                    continue

                for sub_topic in subscribed_topics:
                    if skip_battery and "battery" in sub_topic.lower():
                        continue

                    if sub_topic in self.topic_data:
                        df = self.topic_data[sub_topic]
                        msgs = df[(df['timestamp'] <= time) &
                                  (df['timestamp'] >= time - window_ms)]

                        if not msgs.empty:
                            prev_time = msgs['timestamp'].max()
                            trace_back(sub_topic, prev_time, current_path[:], depth + 1)
                        elif depth <= 2:
                            print(f"no messages found for {sub_topic}")

                current_path.pop()

            visited.remove(topic)

        if start_topic == "actuator_motors" and start_topic in self.topic_data:
            initial_path = [{
                "topic": start_topic,
                "module": "control_allocator",
                "time": end_time
            }]

            ctrl_topics = self.module_graph.get("control_allocator", {}).get('subscribes',
                                                                             ["vehicle_attitude_setpoint"])

            for sub_topic in ctrl_topics:
                if sub_topic in self.topic_data:
                    df = self.topic_data[sub_topic]
                    msgs = df[(df['timestamp'] <= end_time) &
                              (df['timestamp'] >= end_time - window_ms)]

                    if not msgs.empty:
                        prev_time = msgs['timestamp'].max()
                        path_copy = initial_path.copy()
                        trace_back(sub_topic, prev_time, path_copy, depth=1)

            if not all_paths:
                all_paths.append(initial_path)
        else:
            trace_back(start_topic, end_time, [], depth=0)

        filtered_paths = [path for path in all_paths
                          if any(node['module'] in key_modules for node in path)]

        if not filtered_paths:
            if "actuator_motors" in self.topic_data:
                synth_path = [{
                    "topic": "actuator_motors",
                    "module": "control_allocator",
                    "time": end_time
                }]

                if "vehicle_attitude_setpoint" in self.topic_data:
                    vas_df = self.topic_data["vehicle_attitude_setpoint"]
                    vas_before = vas_df[vas_df['timestamp'] <= end_time]
                    if not vas_before.empty:
                        vas_time = vas_before['timestamp'].max()
                        synth_path.append({
                            "topic": "vehicle_attitude_setpoint",
                            "module": "mc_rate_control",
                            "time": vas_time
                        })

                if "mission_control" in self.topic_data:
                    mc_df = self.topic_data["mission_control"]
                    mc_before = mc_df[mc_df['timestamp'] <= end_time]
                    if not mc_before.empty:
                        mc_time = mc_before['timestamp'].max()
                        synth_path.append({
                            "topic": "mission_control",
                            "module": "mission_control",
                            "time": mc_time
                        })

                filtered_paths = [synth_path]
            else:
                filtered_paths = [{
                    "topic": "actuator_motors",
                    "module": "control_allocator",
                    "time": end_time
                }]

        return [sorted(path, key=lambda x: x['time'], reverse=True) for path in filtered_paths]

    def _find_earliest_timestamp(self, module: str, t_start: float, t_end: float) -> float:
        if module not in self.module_graph:
            return None

        published_topics = self.module_graph[module]['publishes']
        earliest_time = None

        for topic in published_topics:
            if topic not in self.topic_data:
                continue

            df = self.topic_data[topic]
            valid_msgs = df[(df['timestamp'] >= t_start) & (df['timestamp'] <= t_end)]

            if not valid_msgs.empty:
                topic_earliest = valid_msgs['timestamp'].min()
                if earliest_time is None or topic_earliest < earliest_time:
                    earliest_time = topic_earliest

        return earliest_time

    def _find_latest_timestamp(self, module: str, t_start: float, t_end: float) -> float:
        if module not in self.topic_data:
            return None
        df = self.topic_data[module]
        valid_msgs = df[(df['timestamp'] >= t_start) & (df['timestamp'] <= t_end)]
        if not valid_msgs.empty:
            return valid_msgs['timestamp'].max()
        return None

    def _print_causal_path(self, paths: List[List[Dict]]) -> None:
        if not paths:
            print("no paths found")
            return

        print(f"found {len(paths)} causal path:")

        for i, path in enumerate(paths, 1):
            if not path:
                continue

            first_node = path[0]
            print(f"{first_node['time']:.3f} : {first_node['module']}")

            for j in range(1, len(path)):
                current_node = path[j]
                prev_node = path[j - 1]
                delta = current_node['time'] - prev_node['time']
                topic_str = f"={current_node['via_topic']}=>" if current_node['via_topic'] else "=>"
                print(f"  +{delta:.3f} {topic_str} {current_node['time']:.3f} : {current_node['module']}")

    def _print_backward_causal_path(self, paths: List[List[Dict]]) -> None:
        if not paths:
            print("no paths found")
            return

        print(f"found {len(paths)} causal path:")

        for i, path in enumerate(paths, 1):
            if not path:
                continue

            prev_time = None
            for j, node in enumerate(path):
                if j > 0:
                    time_delta = prev_time - node['time']
                    print(f"^")
                    print(f"Δt: {time_delta:.3f}")

                print(f"{node['time']:.3f} : {node['topic']} => {node['module']}")
                prev_time = node['time']

    def print_command_analysis(self):
        paths = self.analyze_command_paths()

        for i, path_info in enumerate(paths, 1):
            print(f"path {i}: {path_info['command']}")
            print(f"{path_info['time']}\n")

            last_time = path_info['time']
            for j, node in enumerate(path_info['path']):
                time_diff = node['time'] - last_time if j > 0 else 0
                print(node['module'])

                if 'topics' in node['data']:
                    if node['data']['topics']['publishes']:
                        print(f"Publishes: {node['data']['topics']['publishes']}")
                    if node['data']['topics']['subscribes']:
                        print(f"Subscribes: {node['data']['topics']['subscribes']}")

                if 'values' in node['data']:
                    print(f"actuator:")
                    for motor, value in node['data']['values'].items():
                        print(f"{motor}: {value}")

                last_time = node['time']

    def analyze_command_paths(self):
        mission_df = self.topic_data.get('mission_control')
        if mission_df is None:
            print("no mission control data found")
            return []

        command_paths = []

        for _, row in mission_df[mission_df['event_type'].isin(['ARM', 'MISSION_START'])].iterrows():
            command_time = row['timestamp']
            command_type = row['event_type']

            actuator_df = self.topic_data.get('actuator_outputs')
            if actuator_df is not None:
                responses = actuator_df[
                    (actuator_df['timestamp'] >= command_time) &
                    (actuator_df['timestamp'] <= command_time + 50000)
                    ]

                if not responses.empty:
                    path = self._trace_command_flow(command_time, command_type, responses)
                    if path:
                        command_paths.append({
                            'command': command_type,
                            'time': command_time,
                            'path': path
                        })

        return command_paths

    def _trace_command_flow(self, command_time: float, command_type: str, actuator_responses: pd.DataFrame) -> List[
        Dict]:
        path = []

        mission_module = "DroneMission"
        path.append({
            'module': mission_module,
            'time': command_time,
            'data': {
                'event_type': command_type,
                'topics': self._get_active_topics(mission_module, command_time)
            }
        })

        key_modules = ["Commander", "MulticopterAttitudeControl", "ControlAllocator", "PWMOut"]
        current_time = command_time

        for module in key_modules:
            next_time, topics = self._find_module_activation(module, current_time)
            if next_time:
                path.append({
                    'module': module,
                    'time': next_time,
                    'data': {
                        'topics': topics
                    }
                })
                current_time = next_time

        if not actuator_responses.empty:
            first_response = actuator_responses.iloc[0]
            path.append({
                'module': 'actuator_outputs',
                'time': first_response['timestamp'],
                'data': {
                    'values': first_response['output[0]':'output[3]'].to_dict()
                }
            })

        return path

    def _find_module_activation(self, module: str, after_time: float) -> Tuple[float, Dict]:
        module_info = self.module_graph.get(module, {})
        earliest_time = float('inf')
        active_topics = {'publishes': [], 'subscribes': []}

        for topic in module_info.get('publishes', set()):
            if topic in self.topic_data:
                df = self.topic_data[topic]
                future_msgs = df[df['timestamp'] >= after_time]
                if not future_msgs.empty:
                    msg_time = future_msgs['timestamp'].min()
                    if msg_time < earliest_time:
                        earliest_time = msg_time
                        active_topics['publishes'] = [topic]
                    elif msg_time == earliest_time:
                        active_topics['publishes'].append(topic)

        for topic in module_info.get('subscribes', set()):
            if topic in self.topic_data:
                df = self.topic_data[topic]
                prior_msgs = df[df['timestamp'] <= earliest_time]
                if not prior_msgs.empty:
                    active_topics['subscribes'].append(topic)

        return (earliest_time if earliest_time < float('inf') else None, active_topics)

    def _get_active_topics(self, module: str, time: float) -> Dict[str, List[str]]:
        module_info = self.module_graph.get(module, {})
        active = {'publishes': [], 'subscribes': []}

        for topic in module_info.get('publishes', set()):
            if topic in self.topic_data:
                active['publishes'].append(topic)

        for topic in module_info.get('subscribes', set()):
            if topic in self.topic_data:
                active['subscribes'].append(topic)

        return active

    def _detect_actuator_collision(self, topic: str = "actuator_outputs") -> Optional[Tuple[float, List[float]]]:
        if topic not in self.topic_data:
            return None

        df = self.topic_data[topic]
        if df.empty:
            return None

        output_cols = [col for col in df.columns if col.startswith('output')]
        diffs = df[output_cols].diff()

        threshold = 300

        sudden_changes = (diffs.abs() > threshold).any(axis=1)
        collision_indices = df[sudden_changes].index

        if len(collision_indices) > 0:
            collision_idx = collision_indices[0]
            collision_time = df.loc[collision_idx, 'timestamp']
            collision_values = df.loc[collision_idx, output_cols].tolist()
            return collision_time, collision_values

        return None

    def analyze_mission(self):
        if self.mission_type == "follow":
            self.analyze_follow_mission()
        elif self.mission_type == "avoid":
            self.analyze_landing_and_path()
        else:
            self.analyze_landing_and_path()

    def analyze_follow_mission(self):
        mission_success = False
        target_lost_events = []
        target_found_events = []

        if "mission_control" not in self.topic_data:
            mission_files = [topic for topic in self.topic_data.keys() if "mission" in topic.lower()]
            if mission_files:
                mission_topic = mission_files[0]
                self.topic_data["mission_control"] = self.topic_data[mission_topic]
            else:
                return

        mission_df = self.topic_data["mission_control"]

        land_events = mission_df[mission_df['event_type'] == "EXECUTE_LAND"]
        if not land_events.empty:
            mission_success = True

        ml_events = mission_df[mission_df['event_type'] == "ML_INFERENCE"]

        if len(ml_events) == 0:
            event_types = mission_df['event_type'].unique()

            target_events = mission_df[mission_df['details'].str.contains('target|inference',
                                                                          case=False, na=False)]
            if not target_events.empty:
                ml_events = target_events

        if "actuator_motors" in self.topic_data:
            act_df = self.topic_data["actuator_motors"]

            collision_info = self._detect_actuator_collision("actuator_motors")

            if collision_info:
                collision_time, collision_values = collision_info
                print("Potential Collision")
                print(f"Time: {collision_time:.3f}")
                print("Actuator values at collision:")
                for i, value in enumerate(collision_values, 1):
                    print(f"Motor {i}: {value:.1f}")

                path = self._trace_backward_causal_path("actuator_motors", collision_time, window_ms=200000)
                self._print_backward_causal_path(path)

                nearest_ml = self._find_nearest_ml_event(ml_events, collision_time)
                if nearest_ml is not None:
                    ml_time = nearest_ml['timestamp']
                    time_diff = collision_time - ml_time
            else:
                if not act_df.empty:
                    last_time = act_df['timestamp'].max()
                    path = self._trace_backward_causal_path("actuator_motors", last_time, window_ms=60000)
                    self._print_backward_causal_path(path)

        if len(ml_events) > 0:
            for _, event in ml_events.iterrows():
                details = str(event['details'])
                if "target lost" in details.lower() or "no target" in details.lower():
                    target_lost_events.append(event)
                    self._print_decisions_after_event(mission_df, event['timestamp'])

                elif "target confirmed" in details.lower() or "target detected" in details.lower():
                    target_found_events.append(event)
                    self._print_decisions_after_event(mission_df, event['timestamp'])

    def _find_nearest_ml_event(self, ml_events, timestamp):
        if ml_events.empty:
            return None

        ml_events['time_diff'] = abs(ml_events['timestamp'] - timestamp)

        nearest = ml_events.loc[ml_events['time_diff'].idxmin()]

        if nearest['time_diff'] <= 10000:
            return nearest
        return None

    def _print_decisions_after_event(self, mission_df, event_time, window_ms=5000):
        decisions = mission_df[
            (mission_df['event_type'] == "DECISION") &
            (mission_df['timestamp'] >= event_time) &
            (mission_df['timestamp'] <= event_time + window_ms)
            ]

        if not decisions.empty:
            for _, decision in decisions.iterrows():
                time_diff = decision['timestamp'] - event_time

            if "vehicle_command" in self.topic_data:
                cmd_df = self.topic_data["vehicle_command"]
                cmds = cmd_df[
                    (cmd_df['timestamp'] >= event_time) &
                    (cmd_df['timestamp'] <= event_time + window_ms)
                    ]

                if not cmds.empty:
                    for _, cmd in cmds.head(3).iterrows():
                        time_diff = cmd['timestamp'] - event_time
                        cmd_val = cmd.get('command', 'unknown')
                        print(f"command: {cmd_val}")
        else:
            print("no decisions found")


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    analyzer = DroneCommandAnalyzer()

    graph_file = "v5x.json"
    with open(graph_file, 'r') as f:
        graph_data = json.load(f)
    analyzer.parse_causal_graph(graph_data)
    with open("subclass_output.json", 'r') as f:
        graph_data = json.load(f)
    analyzer.parse_causal_graph(graph_data)

    log_folder = "./avoid_fail"
    if len(sys.argv) > 1:
        log_folder = sys.argv[1]

    analyzer.load_csv_files(log_folder)
    analyzer.analyze_mission()


if __name__ == "__main__":
    main()
