# ALORE: Autonomous Large-Object Rearrangement with a Legged Manipulator

<div align="center">

<!-- [![Project Page](https://img.shields.io/badge/Project%20Page-6DE1D2?style=for-the-badge&logo=safari&labelColor=555555)]( https://zhihaibi.github.io/Alore/)
[![arXiv](https://img.shields.io/badge/arXiv-F75A5A?style=for-the-badge&logo=arxiv&labelColor=555555)](https://arxiv.org/pdf/2503.01474) -->

[![IsaacSim](https://img.shields.io/badge/IsaacSim-4.5.0-9e9e9e.svg?style=flat-square)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.1.0-2e7d32.svg?style=flat-square)](https://isaac-sim.github.io/IsaacLab)
[![ROS Noetic](https://img.shields.io/badge/ROS-Noetic-1976d2.svg?style=flat-square)](http://wiki.ros.org/noetic)
[![Python](https://img.shields.io/badge/python-3.8-fbc02d.svg?style=flat-square)](https://docs.python.org/3/whatsnew/3.8.html)
[![License](https://img.shields.io/badge/License-GPLv3-9e9e9e.svg?style=flat-square)](https://github.com/Zhihaibi/ALORE_Legged_Manipulator/blob/main/LICENSE)



[[Project Page]](https://zhihaibi.github.io/Alore/)
[[Arxiv]](https://arxiv.org/pdf/2602.04214)




</div>

In this work, we present ALORE, an autonomous large-object rearrangement system for a legged manipulator that can rearrange various large objects across diverse scenarios.The proposed system is characterized by three main features: 
- A hierarchical reinforcement learning training pipeline for multi-object environment learning, where a high-level object velocity controller is trained on top of a low-level whole-body controller to achieve efficient and stable joint learning across multiple objects; 
- Two key modules, a unified interaction configuration representation and an object velocity estimator, that allow a single policy to regulate planar velocity of diverse objects accurately;  
- A task-and-motion planning framework that jointly optimizes object visitation order and object-to-target assignment, improving task efficiency while enabling online replanning. 
- Extensive simulations and real-world experiments are conducted to validate the robustness and effectiveness of the entire system, which successfully completes 8 continuous loops to rearrange 32 chairs over nearly 40 minutes without a single failure, and executes long-distance autonomous rearrangement over an approximately 40 m route.

![The proposed system, ALORE, seamlessly integrates perception, planning, locomotion, and grasping, enabling a legged manipulator to perform diverse large-object rearrangement tasks. (b) It achieves stable grasping and accurate planar velocity control across various objects with different masses, while preventing self-collision and object toppling. (c) The system also demonstrates long-term autonomy, running continuously for 40 minutes to complete 8 loops and totally rearrange 32 chairs without a single failure. (d) Moreover, ALORE supports long-distance autonomous rearrangement, moving a chair along an approximately 40\,m route through narrow passages without collisions, over uneven terrain with protrusions, and across floor surfaces of varying materials.](/images/head.png)




# Content Table
- [Installation](#installation)
- [Training in Isaac Lab](#training-in-isaac-lab)
- [Simulation in Isaac Sim](#simulation-in-isaac-sim)
- [Deployment](#Deployment)

# Assets
The robot and object assets can be download in [google drive](https://drive.google.com/drive/folders/1s5F5N6z5PPv24D_w1z2IPGSjyEhkeSEB?usp=drive_link).

# Installation
#### 1. Create conda environment:
```
conda env remove -n alore
conda create -n alore python=3.8
conda activate alore
```

#### 2. Download and Install Isaac Lab
We use [Isaac Sim 4.5](https://docs.isaacsim.omniverse.nvidia.com/4.5.0/installation/download.html) and [Isaac Lab V2.10](https://isaac-sim.github.io/IsaacLab/v1.2.0/index.html). Please install them according to the official guidance. After installation, run example below to check if everthing is ready.
```
# install python module (for rsl-rl)
./isaaclab.sh -i rsl_rl
# run script for rl training of the teacher agent
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-Flat-Anymal-D-v0 --headless
```


#### 3. Download Pinocchio
```
 conda install pinocchio -c conda-forge
```
#### 4. Download FoundationPose
```
git clone https://github.com/NVlabs/FoundationPose
```
Follow the installation commands in [Here](https://github.com/NVlabs/FoundationPose).

#### 5. DDR-OPT
Use the packages under `planning_ddr_opt/` and the [DDR-OPT dependencies](https://github.com/ZJU-FAST-Lab/DDR-opt).
Build OctoMap from source. Its generated `bin/` and `lib/` directories are
local build outputs. NMPC uses the checked-in ACADO sources described in
[solver generation](planning_ddr_opt/nmpc_controller/UAV_CAR_model/README.md).
```
# Run from the repository root, with ROS_WS set to your catkin workspace.
: "${ROS_WS:?Set ROS_WS to your catkin workspace}"
mkdir -p "$ROS_WS/src"
ln -s "$PWD/planning_ddr_opt" "$ROS_WS/src/planning_ddr_opt"
cd "$ROS_WS"
catkin build
```

# Training in Isaac Lab

Set the external paths before launching Isaac Lab. The repository does not
include policy checkpoints.

| Setting | Default |
| --- | --- |
| `ALORE_ISAACLAB_ROOT` | `~/IsaacLab`, with USD assets under `assets/` |
| `ALORE_ISAACSIM_ROOT` | `~/isaacsim` for the separate Go2 asset |
| `ALORE_LOW_LEVEL_POLICY` | `ckpts/unitree_b2z1/model_78000.pt` relative to the repository when the training task is used in place |

When copying the task to an Isaac Lab installation, set
`ALORE_LOW_LEVEL_POLICY` to the absolute path of your low-level checkpoint.

Run from the configured Isaac Lab checkout with the ALORE task installed.

```sh
python scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-Flat-B2Z1MultiObjWBCGNNPLAN-Direct-v0
```
The direct environment uses the modified RSL-RL modules under `Training/`.

The graph reads the 161-value critic observation. Its six arm links use columns
`89:131`, the end effector and contact flag use `131:139`, and the object uses
`139:146` plus the velocity command at `86:89`. These are zero-based Python
slices. Poses in the policy use `[x, y, z, qw, qx, qy, qz]` in the robot base.
Use a checkpoint trained and validated with this exact column mapping.
Tensor dimensions alone cannot establish compatibility.

Run the CPU observation tests from the repository root with
`python -m unittest discover -s tests -v` in an environment with NumPy, SciPy,
PyTorch and PyTorch Geometric.

# Simulation in Isaac Sim

Launch these components from the repository root in separate terminals.
Set `paths.resume_path` in [config.yaml](config.yaml) to the high-level
checkpoint. Relative paths start at the YAML file's directory. The ROS
simulation requires an Isaac Lab environment that also provides the
`robot` and `object` observations used by the bridge.

```sh
python Simulation/isaac_b2_controller/b2z1_highlevel_controller.py
roslaunch plan_manager planner_sim.launch
python Simulation/isaac_b2_controller/b2z1/b2z1_object_fsm.py
```

# Deployment

Set the policy paths in [b2z1.yaml](Deployment/B2_deploy/configs/b2z1.yaml)
relative to that file or use absolute paths. The Z1 Python extension loads its
shared library from the adjacent SDK directory.

### Optional GNN high-level policy

`high_level.use_gnn` defaults to `false`. This runs the single-input
TorchScript model at `high_level_policy_path`. Configurations without this
switch also use the single-input path. The low-level controller is shared.

To enable the GNN, export a flat mixed-task checkpoint from the repository
root in the training environment. Use PyTorch 2.x, PyTorch Geometric,
Gymnasium and the project's RSL-RL 2.x dependencies. The exporter requires
the default ELU networks and `empirical_normalization=False`.

```sh
python -m Training.export_gnn /path/to/model.pt Deployment/B2_deploy/pre_train/object/gnn_policy.pt
```

Set `high_level.use_gnn: true` in the YAML and check `gnn_policy_path`.
The B2 process loads the two-input TorchScript model on CPU and checks for
nine finite actions before opening the motor command channels. It needs
Pinocchio and the configured Z1 URDF. PyTorch Geometric is only needed for
training and export. Check `arm_mount_xyz` against the physical mounting
and the GNN reference angles against the checkpoint.

The actor receives 11 frames of 70 values and a 161-value graph input.
The B2 node computes the six link and gripper stator poses from the same
measured Z1 joint sample. The graph uses the selected object's measured
pose and the commanded velocity. Columns 146 through 160 are unused during
inference. The GNN arm outputs are increments from measured joint angles.

Supply fresh `std_msgs/Bool` messages on `/gripper_contact`, including
`false` when there is no contact. A contact sensor can publish this topic.
Alternatively, set the Z1 node's private `~gripper_contact_torque` parameter
to a calibrated positive threshold in SDK torque units. The Z1 node then
estimates contact from the absolute measured gripper torque. This estimate
is disabled by default. Use only one contact source.

Missing or stale graph inputs pause high-level tracking, clear the base
velocity command and hold the arm target. Verify the frame transforms,
contact signal, policy outputs and timeout behavior offline before enabling
robot motion.

### 1. For obj perception and localization
Run one source of `/env_obs` at a time. The examples below use paths relative
to the repository root. The motion capture option uses VRPN.
```sh
# if use motion capture
source "$ROS_WS/devel/setup.bash"
roslaunch vrpn_client_ros sample.launch 

conda activate alore
python Deployment/perception/env_perception_mocap.py
```

```sh
# Auto perception
## 1) Open camera
roslaunch realsense2_camera rs_camera.launch align_depth:=true

## 2) Localization using Lidar
source "$ROS_WS/devel/setup.bash"

roslaunch livox_ros_driver2 rviz_MID360.launch 

source "$ROS_WS/devel/setup.bash"

roslaunch hdl_localization hdl_localization.launch 

conda activate alore
python Deployment/perception/env_perception_auto.py

## 3) Run the calibrated AprilTag node or an external 6D pose estimator
python3 Deployment/perception/apriltag_pose.py
```

#### Automatic object poses

Publish a timestamped `geometry_msgs/PoseStamped` for each tracked object on
`/object1/pose` through `/object4/pose`. Use meters and ROS quaternion order
`[qx, qy, qz, qw]`. The frame must match the `/odom` header frame or the robot
frame (`~base_frame`, default `base`). Use the image capture time on the same
clock as odometry. Base-frame measurements require an odometry sample within
100 ms. Keep each object's slot stable across frames.

For the included AprilTag node, install `pupil-apriltags`, `cv_bridge`, OpenCV
and SciPy in the ROS Python environment. Set the following private parameters
under `/apriltag_trigger_detect` before starting it.

| Parameter | Meaning |
| --- | --- |
| `~tag_ids` | Integer tag IDs in slot order. The four-object FSM needs four IDs. Omitting this list keeps the legacy trigger-only mode. |
| `~camera_in_base` | Required calibrated camera optical frame in the base, encoded as `[x, y, z, qx, qy, qz, qw]`. |
| `~object_in_tag` | Optional dictionary keyed by tag ID strings. Each value is the object reference frame in its tag frame, using the same encoding. The default assumes coincident frames. |
| `~tag_size` | Tag side length in meters. The default is 0.057 for the existing `tagStandard41h12` setup. |

Check the per-category `object_height_offset` in
`Deployment/B2_deploy/configs/b2z1.yaml`. The controller subtracts this
three-vector in base coordinates. Set it to zero if the detector already
reports the training object's origin. The legacy YOLO range and yaw message
does not provide the full oriented pose and slot ID.

Both perception nodes append four freshness flags to the first 40 values
of `/env_obs`. VRPN pose stamps must use the same clock as ROS. The
publisher stops sending frames when the robot pose expires. The FSM waits
for an initial sighting of all four objects and
sends the selected zero-based slot in field 16 of `/b2z1_control_data`.
Grasping and tracking require a fresh target. The high-level policy also
requires a fresh hand pose. The default `~pose_timeout` is 0.5 seconds.
Verify the detections, transforms and target slots before enabling motion.

### 2. For Unitree Z1 manipulator
```sh
./z1_ctrl  # open the z1 sdk 
conda activate alore
python Deployment/Z1_deploy/z1_control.py # start to sub the target position of z1
```

### 3. For Unitree B2 robot
start the sim to real deploy code
```sh
conda activate alore
taskset -c 1 python Deployment/B2_deploy/deploy_real_b2z1_obj.py eth0 b2z1.yaml
```

### 4. For planner and object rearrangement
```sh
source "$ROS_WS/devel/setup.bash"
roslaunch plan_manager planner_sim.launch 
python Deployment/object_arrangement_fsm.py
```

#### Note
- use taskset -c 0/1/2 python XXX.py, to keep the running code stable (stable HZ).
- once the z1_controller is on, it must be kept running and send the angle to the z1_sdk, or it will lose connect.

# Troubleshooting
- For missing UNITREE_B2Z1Float_CFG in the original Isaaclab, please check /Training/unitree.py
- For the low-level WBC policy for B2Z1, check the low-leve-WBC in https://github.com/Zhihaibi/Interactive-Navigation-for-legged-manipulator


# Acknowledgements
We modify [ddr-opt](https://github.com/ZJU-FAST-Lab/DDR-opt) for task and motion planning. 

We use [foundationPose](https://github.com/NVlabs/FoundationPose) for object pose estimation. 

We modify the [VBC](https://github.com/Ericonaldo/visual_wholebody) for our low-level Whole-Body Controller.
