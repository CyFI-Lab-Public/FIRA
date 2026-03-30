import subprocess
import time
import os
import signal
import sys
import threading

processes = []

def signal_handler(sig, frame):
    for process in processes:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    sys.exit(0)


def monitor_px4_output(process, ready_event):
    try:
        for line in iter(process.stdout.readline, b''):
            line_str = line.decode('utf-8', errors='ignore').strip()

            if "Ready for takeoff!" in line_str:
                ready_event.set()
                break
    except Exception as e:
        print(f"Error monitoring PX4 output: {e}")


def check_directory(path, name):
    expanded_path = os.path.expanduser(path)
    if not os.path.exists(expanded_path):
        print(f"Error: {name} directory does not exist: {expanded_path}")
        return None
    return expanded_path


def main():
    global processes

    signal.signal(signal.SIGINT, signal_handler)

    px4_dir = check_directory('~/Documents/PX4-Autopilot', 'PX4-Autopilot')

    if not px4_dir:
        return

    try:
        agent_process = subprocess.Popen(
            ['micro-xrce-dds-agent', 'udp4', '-p', '8888'],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        processes.append(agent_process)

        px4_process = subprocess.Popen(
            ['make', 'px4_sitl_default', 'gazebo-classic_my_iris__small_city'],
            cwd=px4_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=False
        )
        processes.append(px4_process)

        px4_ready_event = threading.Event()

        monitor_thread = threading.Thread(
            target=monitor_px4_output,
            args=(px4_process, px4_ready_event),
            daemon=True
        )
        monitor_thread.start()

        if px4_ready_event.wait(timeout=300):
            env = os.environ.copy()
            nav_result = subprocess.run([
                'bash', '-c',
                'source ~/ws_sensor_combined/install/local_setup.bash && python3 auto_mission.py'
            ],
                env=env
            )
        else:
            print("????")

    except Exception as e:
        print(f"error {e}")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()


if __name__ == "__main__":
    main()
