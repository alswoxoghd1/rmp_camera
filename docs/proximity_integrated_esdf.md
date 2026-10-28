# 정적·동적 3D ESDF 통합 거리 비교

센서 매핑은 `proximity_distance1..4` → `tof6_1_L,F,R,U`이다. 새 Range 메시지가
수신되면 최신값·측정 시각·수신 번호를 저장한다. 값이 같아도 새 메시지로 취급한다.
조회 대기 중 들어오는 메시지는 최신값으로 합치며 조회 요청을 누적하지 않는다.

전체 조회 상한은 기본 5Hz이며 대기 센서를 순환 처리한다. 센서당 5Hz가 아니다.
조회 시작에 센서 입력을 고정하고 그 측정 시각의 TF를 구한다. offset 기본값은 0이다.
정확한 TF를 최대 100ms 기다린 뒤, 불가능하면 시간 차이 50ms 이내의 최신 TF를
사용한다. 조회 결과와 비교할 입력을 나중에 수신한 센서값으로 교체하지 않는다.

`/rmp_camera/get_integrated_esdf_and_gradient` (`rmp_camera/srv/QueryIntegratedEsdf`)
서비스는 센서 위치에서 기존 static/dynamic 3D ESDF를 읽는다. 한쪽이 미관측이면
다른 쪽의 유효한 값만 사용하고 `partial`로 표시한다. 둘 다 미관측이면 실패한다.
두 값이 있으면 작은 signed distance를 선택한다. 결과 수신 시 오차를 계산한다.

```text
오차 [m] = 통합 ESDF 거리 − 조회에 사용한 proximity 거리
```

ESDF는 모든 방향의 최근접거리이다. 정면의 원통/원뿔 검색이나 센서값에 맞춰 후보를
고르는 처리는 없다. 기울기를 사용할 수 있으면 근사 표면 위치와 정면 기준 각도를
진단에 기록한다. 이 각도는 장애물 매칭이 확인된 최종 센서 bearing이 아니다.

## 지도와 기존 sphere 경로

`IntegratedEsdfNvbloxNode`는 기존 `NvbloxNode`를 상속한다. 동일한 mapper, 입력,
주기, 노드 이름, 토픽과 기존 정적 ESDF 서비스를 유지한다. 통합 서비스는 기존 지도
처리 루프 안에서 직렬 실행되며 맵을 지우거나 ESDF 업데이트를 추가로 강제하지 않는다.
사람 전용 레이어나 human_points 구독은 추가하지 않는다. 사람 깊이는 기존 nvblox
입력 경로로 반영된다.

서비스는 센서 주위 약 5복셀 크기의 각 레이어 값을 GPU→CPU로 전달한다. 이미 생성된
거리장이므로 이 작은 영역 밖에 있는 최근접 장애물도 ESDF 거리값에 반영될 수 있다.
복셀 8개가 모두 관측된 위치는 삼선형 보간하고, 불가능하면 센서가 속한 관측 복셀의
거리로 대체한다. 대체 방식은 `nearest_voxel`로 표시한다. 미관측을 자유 공간으로
만들지 않는다. 거리장 최대거리로 제한된 값은 실제 거리 오차로 발행하지 않는다.

로봇 제거를 위해 원본 mapper를 수정하지 않는다. 지도가 로봇 표면을 포함하면 그
표면이 최근접 후보가 될 수 있다. 신선한 robot collision sphere 정보를 확보한 경우
근사 후보가 로봇 내부인지 검사하고 `nearest_surface_candidate_in_robot`으로 표시한다.
이 검사는 다음 외부 장애물까지의 거리를 복원하거나 ESDF에서 로봇을 제거하지 않는다.
해당 상태의 유한 오차는 지도 비교값이며 외부 장애물 매칭 성공을 뜻하지 않는다.

`map_header.stamp`는 ESDF 갱신 당시 마지막으로 적분한 깊이 시각이고,
`esdf_update_stamp`는 ESDF 갱신 시각이다. 개별 표면의 관측 시각은 알 수 없으므로
`selected_surface_observation_age_s=unknown`을 기록한다. 과거 지도 조회는 지원하지
않으며 측정 시각과 현재 지도 시각의 차이를 검증한다.

추가 읽기·전달 작업이 기존 sphere 발행 주기에 미치는 영향은 장비 실험에서 확인한다.

## 빌드

C++ 컴포넌트와 ROS 서비스 타입을 추가하여 `ament_cmake` 빌드로 전환했다.
기존 Python 실행 항목은 setup.py에서 읽어 모두 설치한다. 아래 스크립트는 기존
rb_ws 설치를 덮어쓰지 않고 /tmp에 빌드한다. 장비나 테스트를 실행하지 않는다.

```bash
cd /home/son_rb/rb_ws/src/rmp_camera
bash scripts/build_integrated_esdf.sh
```

/tmp 파일은 재부팅/정리 시 사라질 수 있다. 필요하면 스크립트를 다시 실행한다.
기존 nvblox와 같은 CUDA/GXF 실행 의존성이 필요하다. 이 워크스테이션의 CUDA 12
런타임은 Python NVIDIA 패키지 경로에 설치되어 있다. 빌드 overlay의 환경 hook이
해당 경로를 `LD_LIBRARY_PATH`에 추가한다. 장비를 켜는 실행 검증은 수행하지 않았다.

## 실행

각 터미널에서 먼저 다음 환경을 적용한다.

```bash
source /opt/ros/humble/setup.bash
source /home/son_rb/rb_ws/install/setup.bash
source /tmp/rmp_integrated_esdf_build/install/setup.bash
```

### 터미널 1 — 근접센서

```bash
ros2 launch ecan_driver proximity_sensor.launch.py
```

### 터미널 2 — 카메라, 로봇 관절, 기존 spheres, 통합 서비스

기존 카메라 런치가 실행 중이면 종료 후 아래 명령으로 다시 시작한다.
`run_integrated_esdf_query` 기본값은 false이므로 true를 명시한다.

```bash
ros2 launch rmp_camera d435_nvblox_dynamic_spheres.launch.py \
  source:=camera \
  use_sim_time:=false \
  run_realsense:=true \
  run_rb10_joint_state_source:=true \
  run_robot_collision_spheres:=true \
  run_robot_self_filter:=false \
  run_robot_obstacle_filters:=true \
  run_people_segmentation:=true \
  run_human_obstacle_spheres:=true \
  integrated_sphere_cover:=true \
  sphere_observation_guard:=off \
  esdf_trim_z_min_cm:=10 \
  run_rviz:=true \
  record_debug_data:=false \
  run_integrated_esdf_query:=true
```

### 터미널 3 — 거리 비교

기존 sphere/point 거리 비교 노드는 종료한다. 동일한 결과 토픽을 사용한다.
이미 같은 URDF의 robot_state_publisher가 실행 중이면 run_robot_tf:=false를 붙인다.

```bash
ros2 launch rmp_camera proximity_integrated_esdf.launch.py comparison_rate_hz:=5.0
```

### 터미널 4 — 오차와 상태 (둘 중 선택)

```bash
ros2 topic echo /rmp_camera/proximity_vision_distance_error_m
```

```bash
ros2 topic echo /rmp_camera/proximity_vision_distance_status
```

오차 배열 순서는 L,F,R,U이다. 다른 센서의 최신 결과를 유지하며 1.5초가 지나면
다음 결과 발행 때 NaN으로 표시한다. 배열 label의 updated_sensor가 이번 조회 센서다.
새 입력이 전혀 없으면 결과를 재발행하지 않으므로 결과 수신 시각도 확인한다.

1번 센서 오차만 보려면 다음 토픽을 사용한다. sensor2..4도 같은 형식이다.

```bash
ros2 topic echo /rmp_camera/proximity_integrated_esdf/sensor1/error_m
```

주요 진단은 esdf_static_distance_m, esdf_dynamic_distance_m, esdf_selected_source,
esdf_static_observed, esdf_dynamic_observed, esdf_partial, query_elapsed_s,
sensor_tf_stamp_delta_s, range_map_stamp_delta_s, nearest_surface_bearing_deg이다.

proximity_distance는 기본 드라이버에서 정전용량+ToF 융합 거리다. tof_distance도
진단용으로 수신하여 tof_input_saturated를 기록한다. 1.000m 융합 입력은 제외하지만
0.99m 융합 입력에서 ToF가 포화된 경우 비교값은 여전히 부적절할 수 있다.

inside/clipped/stale/TF 실패는 정상 거리 일치로 해석하지 않는다. 거리 오차가 작아도
같은 물체를 측정했다는 보장은 없으며 방향과 실험 대상도 함께 확인해야 한다.
