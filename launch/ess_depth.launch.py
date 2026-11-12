"""Official ESS inference, with native D435i depth geometry restored afterward."""
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    engine = str(Path('/home/son_rb/rb_ws/.ess_runtime/models/dnn_stereo_disparity_v4.1.0_onnx/ess.engine'))
    return LaunchDescription([
        DeclareLaunchArgument('ess_engine_file', default_value=engine),
        DeclareLaunchArgument('ess_threshold', default_value='0.4'),
        DeclareLaunchArgument('ess_max_rate_hz', default_value='15.0'),
        Node(package='rmp_camera', executable='ess_depth_node', name='ess_depth_bridge',
             output='screen', parameters=[{'max_input_rate_hz': ParameterValue(
                 LaunchConfiguration('ess_max_rate_hz'), value_type=float)}]),
        ComposableNodeContainer(
            name='rmp_camera_ess_container', namespace='', package='rclcpp_components',
            executable='component_container_mt', output='screen',
            composable_node_descriptions=[ComposableNode(
                name='ess_disparity', namespace='rmp_camera/ess', package='isaac_ros_ess',
                plugin='nvidia::isaac_ros::dnn_stereo_depth::ESSDisparityNode',
                parameters=[{'engine_file_path': LaunchConfiguration('ess_engine_file'),
                             'threshold': ParameterValue(LaunchConfiguration('ess_threshold'), value_type=float),
                             'input_layer_width': 960, 'input_layer_height': 576,
                             'input_qos': 'SENSOR_DATA', 'output_qos': 'SENSOR_DATA'}],
                remappings=[('left/image_rect', '/rmp_camera/ess/left/image_rect'),
                            ('right/image_rect', '/rmp_camera/ess/right/image_rect'),
                            ('left/camera_info', '/rmp_camera/ess/left/camera_info'),
                            ('right/camera_info', '/rmp_camera/ess/right/camera_info'),
                            ('disparity', '/rmp_camera/ess/disparity')])]),
    ])
