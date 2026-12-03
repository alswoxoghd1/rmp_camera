"""ESS stereo depth inference: bridge mode (CPU crop-preserving) or P1 zero-copy NITROS mode."""
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, LoadComposableNodes, Node
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterValue


def _launch_setup(context):
    pipeline = LaunchConfiguration('ess_pipeline').perform(context).strip() or 'bridge'
    if pipeline not in ('bridge', 'nitros'):
        raise ValueError("ess_pipeline must be 'bridge' or 'nitros'")
    target_container = LaunchConfiguration('target_container').perform(context).strip()
    engine_file = LaunchConfiguration('ess_engine_file')
    threshold = ParameterValue(LaunchConfiguration('ess_threshold'), value_type=float)

    actions = []
    if pipeline == 'bridge':
        actions.append(Node(
            package='rmp_camera', executable='ess_depth_node', name='ess_depth_bridge',
            output='screen', parameters=[{'max_input_rate_hz': ParameterValue(
                LaunchConfiguration('ess_max_rate_hz'), value_type=float)}]))
        composable_nodes = [ComposableNode(
            name='ess_disparity', namespace='rmp_camera/ess', package='isaac_ros_ess',
            plugin='nvidia::isaac_ros::dnn_stereo_depth::ESSDisparityNode',
            parameters=[{'engine_file_path': engine_file,
                         'threshold': threshold,
                         'input_layer_width': 960, 'input_layer_height': 576,
                         'input_qos': 'SENSOR_DATA', 'output_qos': 'SENSOR_DATA'}],
            remappings=[('left/image_rect', '/rmp_camera/ess/left/image_rect'),
                        ('right/image_rect', '/rmp_camera/ess/right/image_rect'),
                        ('left/camera_info', '/rmp_camera/ess/left/camera_info'),
                        ('right/camera_info', '/rmp_camera/ess/right/camera_info'),
                        ('disparity', '/rmp_camera/ess/disparity')])]
    else:
        in_width = int(LaunchConfiguration('ess_input_width').perform(context))
        in_height = int(LaunchConfiguration('ess_input_height').perform(context))
        composable_nodes = [
            ComposableNode(
                name='ess_left_resize', namespace='rmp_camera/ess',
                package='isaac_ros_image_proc',
                plugin='nvidia::isaac_ros::image_proc::ResizeNode',
                parameters=[{'input_width': in_width, 'input_height': in_height,
                             'output_width': 960, 'output_height': 576,
                             'keep_aspect_ratio': False,
                             'input_qos': 'SENSOR_DATA', 'output_qos': 'SENSOR_DATA'}],
                remappings=[('image', '/camera0/camera/infra1/image_rect_raw'),
                            ('camera_info', '/camera0/camera/infra1/camera_info'),
                            ('resize/image', '/rmp_camera/ess/left/image_rect_mono'),
                            ('resize/camera_info', '/rmp_camera/ess/left/camera_info')]),
            ComposableNode(
                name='ess_right_resize', namespace='rmp_camera/ess',
                package='isaac_ros_image_proc',
                plugin='nvidia::isaac_ros::image_proc::ResizeNode',
                parameters=[{'input_width': in_width, 'input_height': in_height,
                             'output_width': 960, 'output_height': 576,
                             'keep_aspect_ratio': False,
                             'input_qos': 'SENSOR_DATA', 'output_qos': 'SENSOR_DATA'}],
                remappings=[('image', '/camera0/camera/infra2/image_rect_raw'),
                            ('camera_info', '/camera0/camera/infra2/camera_info'),
                            ('resize/image', '/rmp_camera/ess/right/image_rect_mono'),
                            ('resize/camera_info', '/rmp_camera/ess/right/camera_info')]),
            ComposableNode(
                name='ess_left_format_converter', namespace='rmp_camera/ess',
                package='isaac_ros_image_proc',
                plugin='nvidia::isaac_ros::image_proc::ImageFormatConverterNode',
                parameters=[{'encoding_desired': 'rgb8',
                             'image_width': 960, 'image_height': 576,
                             'backends': 'CUDA',
                             'input_qos': 'SENSOR_DATA', 'output_qos': 'SENSOR_DATA'}],
                remappings=[('image_raw', '/rmp_camera/ess/left/image_rect_mono'),
                            ('image', '/rmp_camera/ess/left/image_rect')]),
            ComposableNode(
                name='ess_right_format_converter', namespace='rmp_camera/ess',
                package='isaac_ros_image_proc',
                plugin='nvidia::isaac_ros::image_proc::ImageFormatConverterNode',
                parameters=[{'encoding_desired': 'rgb8',
                             'image_width': 960, 'image_height': 576,
                             'backends': 'CUDA',
                             'input_qos': 'SENSOR_DATA', 'output_qos': 'SENSOR_DATA'}],
                remappings=[('image_raw', '/rmp_camera/ess/right/image_rect_mono'),
                            ('image', '/rmp_camera/ess/right/image_rect')]),
            ComposableNode(
                name='ess_disparity', namespace='rmp_camera/ess',
                package='isaac_ros_ess',
                plugin='nvidia::isaac_ros::dnn_stereo_depth::ESSDisparityNode',
                parameters=[{'engine_file_path': engine_file,
                             'threshold': threshold,
                             'input_layer_width': 960, 'input_layer_height': 576,
                             'input_qos': 'SENSOR_DATA', 'output_qos': 'SENSOR_DATA'}],
                remappings=[('left/image_rect', '/rmp_camera/ess/left/image_rect'),
                            ('right/image_rect', '/rmp_camera/ess/right/image_rect'),
                            ('left/camera_info', '/rmp_camera/ess/left/camera_info'),
                            ('right/camera_info', '/rmp_camera/ess/right/camera_info'),
                            ('disparity', '/rmp_camera/ess/disparity')]),
            ComposableNode(
                name='ess_disparity_to_depth', namespace='rmp_camera/ess',
                package='isaac_ros_stereo_image_proc',
                plugin='nvidia::isaac_ros::stereo_image_proc::DisparityToDepthNode',
                parameters=[{'input_qos': 'SENSOR_DATA', 'output_qos': 'SENSOR_DATA'}],
                remappings=[('disparity', '/rmp_camera/ess/disparity'),
                            ('depth', '/rmp_camera/ess/depth/image_rect_raw')]),
        ]

    if target_container:
        actions.append(LoadComposableNodes(
            target_container=target_container,
            composable_node_descriptions=composable_nodes))
    else:
        actions.append(ComposableNodeContainer(
            name='rmp_camera_ess_container', namespace='', package='rclcpp_components',
            executable='component_container_mt', output='screen',
            composable_node_descriptions=composable_nodes))
    return actions


def generate_launch_description():
    engine = str(Path('/home/son_rb/rb_ws/.ess_runtime/models/dnn_stereo_disparity_v4.1.0_onnx/ess.engine'))
    return LaunchDescription([
        DeclareLaunchArgument('ess_engine_file', default_value=engine),
        DeclareLaunchArgument('ess_threshold', default_value='0.4'),
        DeclareLaunchArgument('ess_max_rate_hz', default_value='20.0'),
        DeclareLaunchArgument('ess_pipeline', default_value='bridge',
                              choices=['bridge', 'nitros'],
                              description='bridge (native 848x480 depth) or nitros (GPU 960x576 zero-copy)'),
        DeclareLaunchArgument('target_container', default_value='',
                              description='Optional existing component_container_mt name for intra-process NITROS'),
        DeclareLaunchArgument('ess_input_width', default_value='848'),
        DeclareLaunchArgument('ess_input_height', default_value='480'),
        OpaqueFunction(function=_launch_setup),
    ])
