import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("prism_nav")
    default_cfg = os.path.join(pkg_share, "config", "prism_orin_nx.yaml")

    engine_arg = DeclareLaunchArgument("engine_path", default_value="prism_fp16.engine")
    config_arg = DeclareLaunchArgument("config_file", default_value=default_cfg)
    backend_arg = DeclareLaunchArgument("use_cpp_trt", default_value="true")
    fcu_url_arg = DeclareLaunchArgument("fcu_url", default_value="/dev/ttyTHS1:921600")
    launch_cam_arg = DeclareLaunchArgument("launch_realsense", default_value="true")

    realsense_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("realsense2_camera"),
                "launch",
                "rs_launch.py",
            )
        ),
        condition=IfCondition(LaunchConfiguration("launch_realsense")),
        launch_arguments={
            "depth_module.depth_profile": "640x480x30",
            "enable_depth": "true",
            "enable_color": "false",
            "enable_infra1": "false",
            "enable_infra2": "false",
            "enable_gyro": "true",
            "enable_accel": "true",
            "unite_imu_method": "2",
        }.items(),
    )

    mavros_node = Node(
        package="mavros",
        executable="mavros_node",
        output="screen",
        parameters=[
            {
                "fcu_url": LaunchConfiguration("fcu_url"),
                "gcs_url": "",
                "system_id": 1,
                "component_id": 1,
            }
        ],
    )

    prism_cpp_node = Node(
        package="prism_nav",
        executable="prism_trt_node",
        name="prism_trt_node",
        output="screen",
        condition=IfCondition(LaunchConfiguration("use_cpp_trt")),
        parameters=[
            LaunchConfiguration("config_file"),
            {"engine_path": LaunchConfiguration("engine_path")},
        ],
    )

    return LaunchDescription([
        engine_arg,
        config_arg,
        backend_arg,
        fcu_url_arg,
        launch_cam_arg,
        realsense_launch,
        mavros_node,
        prism_cpp_node,
    ])
