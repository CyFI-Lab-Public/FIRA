# FIRA Open Science Artifacts

## Pre-Mission Phase

### Full Causal Graph Construction

#### Extracting Module Causality
- **ArduPilot firmware analysis**: [`pre_mission/causal_graph_generate/ardupilot/ida_plugin.py`](pre_mission/causal_graph_generate/ardupilot/ida_plugin.py)
- **PX4 firmware analysis**: [`pre_mission/causal_graph_generate/px4/ida_plugin.py`](pre_mission/causal_graph_generate/px4/ida_plugin.py)
- **Pixhawk 6C causal graph**: [`pre_mission/BCG/ardupilot/Pixhawk6C.json`](pre_mission/BCG/ardupilot/Pixhawk6C.json)
- **Pixhawk 6X causal graph**: [`pre_mission/BCG/ardupilot/Pixhawk6X.json`](pre_mission/BCG/ardupilot/Pixhawk6X.json)
- **PX4 v5 causal graph**: [`pre_mission/BCG/px4/v5.json`](pre_mission/BCG/px4/v5.json)
- **PX4 v5X causal graph**: [`pre_mission/BCG/px4/v5x.json`](pre_mission/BCG/px4/v5x.json)

#### Identify & Reduce Neural Causality
- **Obstacle avoidance model analysis**: [`pre_mission/model_analysis/obstacle_avoidance.py`](pre_mission/model_analysis/obstacle_avoidance.py)
- **Target following model analysis**: [`pre_mission/model_analysis/target_following.py`](pre_mission/model_analysis/target_following.py)
- **Local navigation model analysis**: [`pre_mission/model_analysis/local_navigation.py`](pre_mission/model_analysis/local_navigation.py)
- **Autonomous landing model analysis**: [`pre_mission/model_analysis/auto_land.py`](pre_mission/model_analysis/auto_land.py)

##### Model Causal Graphs
- **Obstacle avoidance MCGs**: [`pre_mission/MCG/obstacle_avoidance/`](pre_mission/MCG/obstacle_avoidance/) (70.json, 140.json, 210.json)
- **Target following MCGs**: [`pre_mission/MCG/target_following/`](pre_mission/MCG/target_following/) (70.json, 140.json, 210.json)
- **Local navigation MCGs**: [`pre_mission/MCG/local_navigation/`](pre_mission/MCG/local_navigation/) (70.json, 140.json, 210.json)
- **Autonomous landing MCGs**: [`pre_mission/MCG/auto_land/`](pre_mission/MCG/auto_land/) (140.json, 280.json, 420.json)

##### Model Training and Preparation
- **Pre-trained models**: [`pre_mission/model/`](pre_mission/model/)
- **Training scripts**: [`pre_mission/model_prepare/`](pre_mission/model_prepare/)

## During-Mission Phase

### Module Events for Transmission
- **Mission execution controller**: [`during_mission/auto_mission.py`](during_mission/auto_mission.py)
- **Automated mission runner**: [`during_mission/auto_run.py`](during_mission/auto_run.py)

### Critical Neuron Groups Transmission
- **Binary data transmission**: [`during_mission/transmission/binary/`](during_mission/transmission/binary/)
- **Model data transmission**: [`during_mission/transmission/model/`](during_mission/transmission/model/)

#### Mission Data Collection
- **Collected causal data**: [`during_mission/mission_collected_data/`](during_mission/mission_collected_data/)
- **Online learning models**: [`during_mission/online_learning_model/`](during_mission/online_learning_model/)

## Reconstructing Accident Causality

### Reconstructing Accident Timelines
- **Forensic analysis tool**: [`after_accident/forensics.py`](after_accident/forensics.py)
- **Model reconstruction**: [`after_accident/model_reconstruct.py`](after_accident/model_reconstruct.py)

### Validating Model Responsibility
- **Target following analysis**: [`after_accident/whitebox/pixel_check_follow.py`](after_accident/whitebox/pixel_check_follow.py)
- **Landing model analysis**: [`after_accident/whitebox/pixel_check_land.py`](after_accident/whitebox/pixel_check_land.py)
- **Local navigation analysis**: [`after_accident/whitebox/pixel_check_loc.py`](after_accident/whitebox/pixel_check_loc.py)
- **Obstacle avoidance analysis**: [`after_accident/whitebox/pixel_check_obs.py`](after_accident/whitebox/pixel_check_obs.py)
- **Analysis results**: [`after_accident/whitebox_result/result.txt`](after_accident/whitebox_result/result.txt)

#### Updated Models
- **Post-incident updated models**: [`after_accident/updated_model/`](after_accident/updated_model/)
