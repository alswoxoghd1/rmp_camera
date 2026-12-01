# 상시 통합 복셀 거리 측정

노드/실행 파일: `proximity_voxel_distance_node`.
런치: `proximity_voxel_distance.launch.py`.

거리·오차·선택 소스·시각을 한 TXT로 남기고 종료 시 통계를 계산하는 별도 런치는
[거리 비교 TXT 기록과 분석](proximity_distance_analysis.md)을 참고한다.

정적 ESDF의 관측된 음수 복셀, `/nvblox_node/dynamic_points`,
`/rmp_camera/human_points`를 base_link의 5cm 격자로 통합한다. 공통 원점은
`[0,0,0]`이며 중복 칸은 하나로 합친다. 출처 비트는 static=1, dynamic=2,
human=4이고 중복은 OR로 보존한다. 2D static_esdf_pointcloud와 sphere 생성 후
디버그 복셀을 입력으로 사용하지 않는다.

센서 순서는 tof6_1_L,F,R,U이다. 비전 거리 계산은 근접센서 수신과 무관하게 계속 수행한다.
근접센서 Range를 받으면 같은 계산 주기에서 거리 차이도 발행한다. 각도 계산은 없다.
정적 경로는 최신 센서 TF를, 사람·동적 경로는 해당 점군 header stamp의 센서 TF를 읽고
`t + R * local_surface_offset`을 조회 기준점으로 쓴다. 시간은 정수 나노초로 TF에 전달한다.
sensor_surface_offsets_m은 L,F,R,U 순서의 센서별 local XYZ 12개 값이다.
L/R은 측정면 사이 실측 11cm를 맞추기 위해 각각 local X=-0.005m로 설정했다.
URDF 원점 사이 12cm에서 대칭으로 안쪽 5mm씩 이동한다는 가정이며, 개별 센서의
3D 측정면 위치를 완전히 보정했다는 의미는 아니다. F/U는 0으로 미보정 TF 원점을
사용한다. URDF TF 원점 자체는 바뀌지 않고 거리 계산 기준점과 앞쪽 판정 평면만 이동한다.

## 주기와 거리 정의

- 네 센서를 매 tick 함께 계산: 최대 10Hz.
- 정적 ESDF 읽기: 2Hz, 성공 결과 캐시 최대 1초.
- 동적/사람: 소스별 최근 메시지를 최대 32프레임 보관한다. 수신 나이와 메시지 나이는
  동적 `max_dynamic_cloud_age_s=0.8`초, 사람 `max_cloud_age_s=0.5`초 이내로 제한한다.
  같은 소스별 한계를 과거 센서 TF 조회에도 적용하고, 해당 시각의 TF를 조회할 수 있는 가장 최신 프레임을
  사용한다. 최신 프레임의 TF가 미래 외삽으로 실패하면 이전의 신선한 프레임을 사용하고,
  모든 프레임의 TF가 없으면 그 소스를 제외한다. 최신 TF로 대체하지 않는다.
  중복/역순 header stamp는 새 프레임으로 받지 않는다. 선택된 프레임을 처음 처리할 때 복셀화한다.
  base_link로 변환한 유한한 원래 점 좌표와 복셀별 평균 좌표·점 개수도 보관한다.
- 공통 계산 영역: 아래 설명의 정적 sphere 조회 상자 안에 중심이 있는 복셀만 사용.
- 연결군 크기 필터: 중복 제거한 통합 복셀의 6-neighbor 연결군이 5개 이상일 때만 유지.
- 검색 범위: 각 센서 **앞쪽 반공간**에서 1.5m. 좁은 원뿔/FOV 제한 없음.
  정면은 센서 로컬 +X(`sensor_forward_axis`)를 TF 회전으로 base_link에 변환한다.
  센서 기준점 s, 정면 f, 복셀 중심 c에 대해 `(c-s) dot f > 1e-9`인 복셀만
  센서별 거리 후보로 사용한다. 정면 방향은 로봇 관절 자세에 따라 갱신한다.
  측정면에 걸친 복셀은 중심으로 앞뒤를 구분하므로 경계에서 5cm 격자 근사가 남는다.
- 거리: 정적 ESDF는 **복셀 중심**, 사람·동적 점군은 아래의 **Huber 대표 관측점**까지의
  유클리드 거리다. 기본으로 유효 최소거리 후보에 아래의 급격한 거리 증가 확인을 적용한다.
  `target_tracking_enabled:=false`이면 기존처럼 모든 소스의 유효 후보 중 최소거리를 선택한다.
- `use_point_representatives:=false`는 모든 복셀 중심 방식,
  `cloud_distance_method:=nearest_centroid`는 기존 사람/동적 복셀별 평균점 최소거리 방식이다.

### 기존 복셀 필터 + 원래 점군 + Huber 대표거리

사람·동적 점군에는 다음을 **소스별·프레임별·센서별**로 적용한다.

1. 영역, 로봇, 연결군 크기(5개), 센서 앞쪽 필터를 통과한 복셀에 속한 원래 점만 추출한다.
   원래 점에도 앞쪽 반공간, 공통 영역, 1.5m 검색 한계를 적용한다.
2. 처음에는 원래 점 중 센서 기준점에서 가장 가까운 점을 영역 기준점으로 잡는다.
   이후에는 아래의 표면 영역 연결 방식을 사용한다. 현재 영역 기준점에서 반경
   `huber_local_radius_m=0.05`m 안에 있고 **같은 현재 프레임의 6-neighbor 연결군**에 속한 점을 모은다.
   전체 손이나 전체 물체를 하나의 거리로 평균내는 방식은 아니다. 연결군이 같아도 같은
   물체라는 보장은 없으며, 지역 반경으로 섞이는 범위를 제한한다.
3. 점마다 `d_i = ||p_i-s||`를 구한다. 거리 중앙값으로 시작한 뒤 Huber IRLS를 반복한다.
   잔차 `r_i=d_i-mu`에 대해 `w_i=min(1, delta/|r_i|)`이며 잔차 0의 가중치는 1이다.
   `mu=sum(w_i*d_i)/sum(w_i)`로 갱신한다. `huber_delta_m=0.01`m를 넘는 잔차의 영향이 줄어든다.
   최대 30회, 갱신 차이 1e-6m 이하에서 수렴으로 판정한다. NumPy로 구현했으며 별도 설치가 없다.
4. 지역 안에서 Huber 추정거리 mu에 가장 가까운 **실제 관측점**을 끝점으로 선택한다.
   발행 `distance_m`은 그 점까지의 실제 유클리드 거리다. 연속 추정값
   `huber_estimate_distance_m`과 그 값으로부터의 차이 `huber_endpoint_snap_m`도 기록한다.
   RViz 선 끝점과 거리값이 일치하고, 복셀 중심이나 합성 평균점으로 옮기지 않는다.
5. 지역 점이 `huber_min_points=3`개 미만이면 `insufficient_local_points`, 수렴하지 않으면
   `huber_not_converged`로 그 소스를 제외한다. 최소거리로 자동 대체하지 않는다.
   다른 소스도 대상 연결 검사와 현재 관측 조건을 통과해야 사용할 수 있다. 점이 있지만 대표거리 조건을 만족하는
   소스가 하나도 없으면 `no_usable_cloud_representative`와 NaN이다.

세 임곗값은 초기 실험값이다. 근접센서 거리값은 지역/대표점 선택에 사용하지 않는다.
시간 버퍼, 점군 시각 TF, 같은 프레임 중복 비교 제외는 기존과 동일하다. 평면 가정이나
거리값의 시간 평균은 사용하지 않는다. 아래의 공간 기반 표면 영역 연결만 추가한다.
이 변경은 소수 극단점의 영향과 가까운 후보 사이의 불필요한 전환을 줄이지만,
일관된 TF/깊이 편향, 잘못 선택된 물체, 큰 잡음 연결군, 소스 전환은 해결하지 않는다.
입력으로 받은 원래 점은 보존하되 상위 노드에서 이미 제거/다운샘플된 점은 복원하지 않는다.
정적 중심 방식의 격자 오차도 남는다.

`distance_definition`은 Huber 점 선택 시
`sensor_surface_reference_point_to_huber_selected_observation`, 기존 평균점 선택 시
`sensor_surface_reference_point_to_observation_centroid`, 중심 선택 시
`sensor_surface_reference_point_to_voxel_center`다. `distance_endpoint_m`은 거리 끝점,
`voxel_center_m`은 필터/표시용 중심이다. `representative_point_count`는 선택된 칸의
유효 점 수이고 **Huber에 사용한 전체 점 수는 `huber_local_point_count`**다.
`huber_local_voxel_count`, `huber_downweighted_point_count`, `huber_weight_sum`, `huber_iterations`,
`raw_min_endpoint_m`도 기록한다. 소스별 `{dynamic,human}_huber_status`로 제외 이유를 확인한다.

### 프레임 사이 표면 영역 연결

복셀 한 변 5cm는 필터용 격자 크기이고, 지역 반경 5cm는 원래 점을 모으는 범위다.
후자는 지름 10cm 영역으로 여러 칸의 점을 포함할 수 있다. **Huber 가중치 임계값은
별도 `huber_delta_m=0.01`m**다. 이 세 값의 역할은 다르다. 반경을 키우기만 해서는
프레임마다 최근접 후보가 달라지며 영역이 바뀌는 문제를 해결하지 못한다.

기본 `huber_track_region=true`에서는 센서·사람/동적 소스별로 이전 영역의 기준점을 기억한다.

1. 새 점군의 필터를 통과한 원래 점 중 **이전 영역 기준점에 가장 가까운 점**을 찾는다.
   거리가 `huber_region_match_distance_m=0.08`m 이내이면 그 점을 현재 영역 기준점으로 사용한다.
   연결군 번호는 프레임마다 다시 생기므로 번호를 비교하지 않는다. 복셀 번호가 바뀌어도
   공간상 이어지는 표면이면 계속 계산한다.
2. 현재 기준점 반경 5cm, 같은 현재 연결군의 점으로 Huber 거리를 새로 계산한다.
   이전 거리나 이전 점들을 평균에 넣지 않는다. 기준점은 대응된 실제 점을 따라 갱신하며,
   지역 점들의 평균으로 매번 재중심화하지 않는다. 같은 형상에 stamp만 새로 붙어도
   영역이 표면을 따라 저절로 이동하는 현상을 피한다.
3. 전체 앞쪽 범위의 최근접 영역도 함께 검사한다. 그 영역의 현재 Huber 대표거리가
   추적 영역보다 더 짧고 필터/최소 점 수/수렴 조건을 만족하면 **같은 계산에서 즉시 선택**한다.
   전환 확인 프레임 수, 3cm 거리 문턱, 영역 중심 사이 최소 간격 조건은 적용하지 않는다.
   동일한 거리라면 대응된 현재 영역을 유지한다. 같은 stamp 재사용/이전 stamp는
   추적 상태를 갱신하지 않으며 새 비교 표본으로 기록하지 않는다.
4. 이전 영역에 대응하는 점이 없거나 점 수/수렴 조건을 만족하지 않으면 현재 최근접
   사용 가능 영역으로 다시 시작한다. 현재 사용할 대표거리도 없으면 NaN이다.
   과거 거리값을 그대로 정상 거리로 유지하지 않는다. 처리한 점군 사이 간격이
   `huber_track_max_gap_s=0.5`초보다 커도 재탐색한다. 계산 영역 변경 시 영역 연결 상태를 지운다.

이 방식은 원래 점 하나의 전역 최단거리 대신 **현재 영역의 Huber 대표거리**를 선택한다.
새로운 가까운 유효 영역에는 전환 대기를 두지 않는다. 공간 연속성만으로 동일 물체를
보장하지는 못하고, 표면이 가려져 재탐색하거나 정적/사람/동적 소스가 바뀌면 거리
변화는 남을 수 있다. 정적 ESDF에는 이 연결 처리를 적용하지 않는다.
`huber_track_region:=false`는 이전의 프레임별 최근접 영역 Huber 방식이다.

이전 실행 명령/YAML과의 호환을 위해 `huber_switch_margin_m`, `huber_switch_frames`는
입력으로 받지만 **무시**한다. 오래된 명령에서 3프레임을 지정해도 대기는 적용되지 않는다.
진단에는 실제 적용 값인 0m/1프레임을 기록한다.

`huber_tracking_status`는 acquired/tracking/switched_to_closer_region/reacquired/
region_lost/reacquired_after_gap/reused_frame/disabled로 구분한다.
`huber_pending_switch_frames`는 이전 TXT 열과의 호환을 위해 남기며 항상 0이다.
`huber_region_anchor_m`,
`huber_region_center_m`(현재 지역 점의 Huber 가중 중심),
`huber_region_association_distance_m`도 TXT와 진단에 기록한다.

같은 선택 소스·프레임·센서 위치의 `raw_min_distance_m`(원래 점 최소거리),
`legacy_centroid_distance_m`(기존 평균점 최소거리), Huber 대표거리를 TXT에 함께 기록한다.
`raw_min_distance_error_m`은 동일 시각으로 맞춘 동일 센서값과의 차이다.
정적 선택 또는 Huber를 끈 상태에서는 원래 점 최소거리 출력이 NaN이다.
소스별 원래 점 최소거리도 `{dynamic,human}_raw_min_distance_m`에 남긴다.
기존 중심 방식의 소스별 최솟값은 `{dynamic,human,static}_voxel_center_distance_m`이다.

정적 조회는 `update_esdf=false`, `visualize_esdf=false`, clear 배열은 비어 있다.
현재 nvblox mapper/ESDF, 충돌구 설정, sphere 생성 로직을 수정하지 않는다.
조회·DDS 전달·복셀 처리 비용은 추가되며 실제 달성 주기/기존 sphere 영향은 장비에서
확인해야 한다. 정적 ROI는 센서 위치 AABB+1.55m와 공통 계산 영역의 교집합이며
최대 백만 복셀로 제한한다. 지도 복셀 크기가 5cm와 다르면
static_voxel_size_mismatch를 표시한다.

## 갑자기 멀어지는 거리의 짧은 확인

거리 비교 노드의 기존 3D 대상 연결을 거리 변화 검사로 교체했다. 구 생성·융합, Nvblox,
6방향 연결, 최소 5복셀, Huber 최소 3점은 유지한다. 근접센서 값은 선택에 사용하지 않는다.
기존 `target_tracking_enabled` 이름을 유지하지만 이제 3D 추적이 아니라 이 검사 활성화 여부다.

- 각 센서의 유효 최소거리 후보를 먼저 구한다. 소스 이름과 무관하게 처리한다.
- 직전 정상 거리보다 100mm 미만 멀어지거나 가까워지면 즉시 반영한다.
- 100mm 이상 멀어지면 최대 0.8초 보류한다. 보류 중 NaN, RViz는
  `checking farther distance`, 진단은 `target_jump_pending`이다. 이전 값을 측정값으로 복제하지 않는다.
- 원래 거리 근처 후보가 돌아오면 즉시 반영한다.
- 0.8초 동안 비슷한 먼 후보(확인 기준 거리와 차이 100mm 미만)가 서로 다른 시각의 결과에서
  2회 이상 확인되고 종료 시점에도 유효하면 채택한다. 같은 캐시는 확인 횟수를 늘리지 않는다.
  점군은 원래 헤더 시각, static은 ESDF 조회 생성 시각으로 중복을 구분한다.
  새 static 조회는 현재 표면이 새로 관측됐다는 증명이 아니므로 지도 잔상은 여전히 한계다.
- 후보 누락이나 다른 먼 거리로 변경되면 확인 횟수를 초기화하되 0.8초 마감은 연장하지 않는다.
  마감 때 확인이 부족하면 NaN으로 종료하고 오래된 기준을 버린다. 이후 새 유효 결과로 시작한다.
- TF만 잠깐 누락되면 첫 누락부터 최대 0.2초 동안 확인 횟수를 보존한다. 현재 센서 TF 또는
  마지막 확인 소스의 과거 시각 센서 TF가 없어서 유효 후보를 만들지 못한 경우에만 적용한다.
  누락 중에는 NaN이다. 복귀 시 확인 기준 거리와 차이 100mm 미만인 **새 관측**이 있어야
  확인을 이어간다. 같은 캐시의 재등장은 복귀 증거가 아니며 0.2초 안에서만 새 관측을 기다린다.
  0.2초 초과, 다른 먼 후보, 일반 후보 누락(Huber·연결군·점군 신선도·로봇 형상 실패)은
  확인 횟수를 초기화한다. TF 보존도 0.8초 마감을 연장하지 않으며 마감 시 미복귀면 NaN으로 종료한다.
- 보류 상태가 아닐 때도 기준을 새 관측으로 갱신하지 못한 채 1초가 지나면 기준을 버린다.
  TF/로봇 형상 실패 시에도 이 만료는 동작한다. 같은 캐시 반복은 기준 수명을 연장하지 않는다.

설정/launch 인자는 `target_jump_threshold_m=0.10`, `target_jump_wait_s=0.8`,
`target_forget_after_s=1.0`, `target_tf_gap_grace_s=0.2`다. 마지막 값을 0으로 설정하면
TF 누락 즉시 확인을 초기화하는 기존 동작이다. 기존 3D 반경, 빈 공간 증명, 별도 CameraInfo 및
현재 깊이 표면 지지 검사는 제거했다. 원래 소스/깊이/TF 유효성 검사는 유지한다.

`target_status`: target_acquired / target_distance_accepted / target_jump_pending /
target_far_confirmed / target_motion_confirmed / target_confirmation_insufficient / target_unavailable.
진단에 기준 거리, 보류 후보 거리, 보류 경과 시간, 새 결과 확인 횟수를 기록한다.
TF 진단은 `target_tf_gap_grace_s`, `target_tf_gap_elapsed_s`, `target_tf_gap_status`
(none / preserved / waiting_new_observation / recovered / expired / candidate_changed / reset_non_tf)다.
연속 이동 조기 통과는 아래 조건을 모두 만족할 때 `target_motion_confirmed`로 현재 관측을
반영한다. 값을 예측해 출력하거나 근접센서로 후보를 선택하지 않는다.

- 마지막 정상 관측을 포함해 **같은 dynamic 또는 human 소스**의 새 관측 3개가 필요하다.
  static은 조회가 새로워도 표면 관측이 새롭다는 보장이 없어 조기 통과 근거로 사용하지 않는다.
- 관측 시각과 노드 수신 처리 간격 모두 0.4초 이내, 전체 관측 시간은 0.1초 이상이다.
  현재 점군 헤더 시각은 계산 시각에서 0.25초 이내여야 한다(미래 허용 0.05초).
- 각 구간에서 10mm 이상 계속 멀어지고 거리 변화 속도가 각각 1.5m/s 이하다.
- 첫 구간 속도로 다음 관측을 예상했을 때 실제 거리와의 차이가 50mm 이하다.
- 큰 불연속, 소스 변경, 일반 후보 누락은 그 보류 구간의 조기 통과를 금지한다.
  처음 큰 점프를 이후 작은 변화로 덮어 조기 통과시키지 않는다. 짧은 TF 누락은 기존 0.2초
  조건 안에서만 보존한다. 같은 캐시는 관측 횟수에 포함하지 않는다.
- 조건이 부족하면 기존 100mm·0.8초 확인을 계속한다. static으로 바뀌어도 비슷한 거리면
  기존 즉시 반영 규칙은 유지되며, 소스가 dynamic이라는 이유만으로 통과하지 않는다.

추가 설정은 `target_motion_enabled=true`, `target_motion_max_gap_s=0.4`,
`target_motion_max_speed_mps=1.5`, `target_motion_tolerance_m=0.05`다. 조기 통과만 끄려면
`target_motion_enabled:=false`를 사용한다. TF 허용을 포함한 나머지 검사는 유지된다.
진단에 `target_motion_status`, `target_motion_samples`, `target_motion_speed_mps`,
`target_motion_residual_m`과 위 설정값을 기록한다. 기준 관측도 3개 중 하나로 센다.

입력 지연 진단으로 소스별 `_latest_input_stamp_s`, `_latest_input_age_s`,
`_selected_history_lag_s`를 추가했다. 최신 수신 입력 자체가 오래된 것인지, 새 입력이 있어도
TF 때문에 과거 프레임을 고른 것인지 구분한다. dynamic 점군 헤더는 Nvblox 발행 시각이므로
이 값만으로 카메라 촬영부터 ESS 추론까지의 전체 지연을 측정할 수는 없다.

이 조건은 새 데이터가 충분할 때 대기를 줄이기 위한 초기 설정이다. 연속적인 잘못된 표면이
조건을 만족할 가능성은 남아 있으며, 입력이 약 1초씩 끊기는 상황에서는 조기 통과하지 않는다.
시작부터 잘못된 후보이거나 오선택이 계속되면 걸러낼 수 없으며, 실제로 멀어진 물체는
최대 0.8초(다음 계산 틱까지의 지연 추가) 뒤 반영된다. 갑자기 가까워지는 오선택은 이 검사의 대상이 아니다.

수동 초기화는 네 센서의 거리 검사와 Huber 연결 상태만 초기화한다.

```bash
ros2 service call /proximity_voxel_distance_node/reset_target_tracking std_srvs/srv/Trigger '{}'
```

## 측정 불가와 비교 불가

- 비전 거리 NaN: 먼 후보 확인 중/확인 부족, Huber 지역 점 3개 미만/수렴 실패,
  5복셀 미만 연결군, 영역/전방/로봇 제외 후 후보 없음, 소스·TF·로봇 형상 유효성 실패.
- 비전 거리는 있어도 오차 비교 불가: 근접센서 누락·오래됨·범위 오류, 시각 차이 초과,
  이미 비교한 동일 점군 프레임. 검은 근접센서 그래프는 기록값을 계속 표시한다.

## 근접센서 거리와 비교

`/proximity_distance1`~`4`의 `sensor_msgs/Range`를 각각 tof6_1_L/F/R/U에 대응시킨다.
현재 ECAN 드라이버는 range/min_range/max_range를 mm로 발행하므로 모두
`range_scale=0.001`로 m 단위로 변환한다. 다른 단위의 드라이버를 쓰면 이 설정을 조정한다.

런치 인자 `range_source`로 비교 입력을 선택할 수 있다.

- `config`(기본): YAML의 range_topics를 사용한다.
- `proximity`: `/proximity_distance1`~`4`를 사용한다.
- `tof`: `/tof_distance1`~`4`를 사용한다. 센서 순서와 계산 방식은 동일하다.

ToF도 현재 드라이버에서 mm 단위다. 이 옵션은 입력 토픽만 변경하고 range_scale은
YAML 설정을 사용한다. tof를 선택하면 sensor_distance_m에 ToF 거리(m)를 발행하며
distance_error_m은 비전 계산 거리 − ToF 거리다. 출력 토픽 이름은 동일하다.

현재 근접센서 드라이버 런치의 기본 `tof_clamp_max_mm=1000.0`으로 CAN ToF 값을
최대 1.0m로 제한한다. 상한에 도달한 ToF 값을 정확한 실제 거리로 해석하지 않는다.
드라이버 설정은 이 옵션으로 변경하지 않는다.

매 거리 계산 tick(최대 10Hz)에서 선택된 소스에 맞춰 센서값을 구한다.

`distance_error_m = distance_m - sensor_distance_m`

양수는 비전 계산 거리가 더 멀고, 음수는 비전 계산 거리가 더 가깝다는 의미다.
**정적 ESDF 또는 비전 거리 없음:** 기존 방식대로 그 tick의 최신 센서값으로 비교한다.
같은 정적 캐시나 같은 센서 메시지를 신선도 조건 내에서 다시 비교/기록한다.

**사람·동적 점군:** 센서별 `range_history_s=2.0`초 이력을 타임스탬프 순으로 저장하며,
최대 `range_history_max_samples=2000`개로 제한한다. 같은 stamp의 센서 메시지는 기존 항목을
교체한다. 점군 header stamp에 가장 가까운 센서 메시지를 선택하고, 동률이면 이전 시각을
선택한다. 거리값의 유사성으로 센서 샘플을 고르지 않으며 보간도 하지 않는다.
점군-센서 stamp 차이 한계는 `max_cloud_range_stamp_delta_s=0.03`초다.
가장 가까운 메시지가 유효하지 않으면 다른 거리값으로 바꿔 비교하지 않는다.

성공한 비교는 센서·소스·점군 stamp당 한 번만 새 표본으로 발행한다. 같은 프레임으로
돌아오거나 반복 사용하면 `comparison_status=reused_vision_frame`,
`comparison_sample_is_new=False`로 표시하고 오차 배열의 해당 칸은 NaN이다.
센서별 sensor_distance_m/distance_error_m Float32는 중복 tick에 새 메시지를 발행하지 않는다.
비전 거리와 RViz는 계속 갱신한다. TF/센서값이 늦게 준비되면 신선도 조건 내에서 재시도하며,
같은 프레임의 같은 실패 상태도 반복 기록하지 않는다. 실패 뒤의 첫 성공은 기록한다.
기록 런치는 이 플래그를 사용해 사람/동적 중복 비교를 TXT와 통계에서 제외한다.

센서 수신 나이와 메시지 시각 나이는 각각 최대 0.5초다. 정적 경로의 계산 tick과 센서
stamp 차이는 기존 최대 0.2초를 사용한다. 양의 유한 값이면서 메시지의 min_range~max_range 안이어야 비교한다.
1.0m도 이 조건을 만족하면 그대로 비교하며, 메시지 값만으로 포화 여부를 판단하지 않는다.
계산 거리가 NaN이거나 센서값이 없고/오래됐고/유효하지 않으면 오차는 NaN이다.
비전 거리 계산과 RViz 표시는 근접센서 드라이버 없이도 계속 수행한다.

발행 토픽은 다음과 같다. 배열은 모두 센서 1~4(L,F,R,U) 순서다.

| 토픽 (`/rmp_camera/proximity_voxel_distance` 아래) | 내용 |
| --- | --- |
| `/distance_m` | 비전 거리: 정적 복셀 중심 또는 사람·동적 대표 관측점까지, m |
| `/sensor_distance_m` | 정적: 최신 센서값, 사람/동적: 점군 시각에 맞춘 센서값, m |
| `/distance_error_m` | 비전 거리 − 근접센서 거리, m |
| `/sensor1/distance_m`~`/sensor4/distance_m` | 센서별 비전 거리 Float32 |
| `/sensor1/sensor_distance_m`~`/sensor4/sensor_distance_m` | 센서별 실측 거리 Float32 |
| `/sensor1/distance_error_m`~`/sensor4/distance_error_m` | 센서별 거리 차이 Float32 |
| `/sensor1/raw_min_distance_m`~`/sensor4/raw_min_distance_m` | Huber와 같은 선택 점군의 원래 점 최소거리, m |
| `/sensor1/raw_min_distance_error_m`~`/sensor4/raw_min_distance_error_m` | 원래 점 최소거리 − 같은 시각 센서값, m; 중복 비교 미발행 |

`/status`의 기존 메시지는 비전 계산 상태이며, 센서 비교 상태는 values 안의
`comparison_status`로 확인한다. no_range, stale_range, invalid_range,
range_out_of_bounds, invalid_range_stamp, range_stamp_in_future,
range_calculation_time_mismatch, range_vision_time_mismatch, reused_vision_frame,
vision_distance_unavailable 등을 구분한다.
sensor_distance_m은 마지막 수신값 자체이므로 오래되거나 범위 밖이어도 숫자가 남을 수
있으며, 비교 유효성은 comparison_status와 distance_error_m을 확인한다.

사람/동적 비교의 진단에는 `vision_sample_id`, `vision_stamp_s`, `vision_stamp_ns`,
`range_vision_stamp_delta_s`(센서-점군, 부호 있음), `range_vision_abs_stamp_delta_s`를 남긴다.
`comparison_policy=nearest_buffered_range_at_cloud_stamp`와
`comparison_reference_stamp_s`로 정적 최신값 비교와 구별한다. `sensor_position_m`과
`sensor_tf_stamp_s`는 실제 거리 계산에 사용한 과거 자세이며 `latest_sensor_position_m`과
`latest_sensor_tf_stamp_s`는 현재 자세다. 거리선은 계산 시각의 센서 위치에서 시작하고
별도 센서 TF 축 표시는 최신 자세를 보여 준다.

점군 유효기간은 런치 인자 `max_dynamic_cloud_age_s:=0.8`로 동적 소스만 조정한다.
사람은 YAML의 `max_cloud_age_s=0.5`를 유지하며, static 캐시·깊이·센서 신선도와
장애물 구 생성·융합의 유지시간은 바꾸지 않는다. `/status`와 TXT의 `details_json`에는
`dynamic_max_age_s`, `human_max_age_s`로 적용 한계를 남긴다.
유효기간 내에서 같은 점군을 유지해도 중복 비교는 새 표본으로 기록하지 않는다.

입력 점군의 header와 센서 메시지 시각을 맞추는 방식이다. 점군 header가 촬영 시각을
유지하지 않거나 센서 메시지가 실제 측정 시각 대신 발행 시각을 쓰면 내부 처리/필터 지연은
남는다. 정적 ESDF의 관측 시각은 여전히 알 수 없으며 정적 비교 방식은 바꾸지 않는다.
앞쪽 반공간의 최근접 복셀은 근접센서가 감지한 대상과
다를 수 있으므로 이 차이만으로 센서의 절대 측정 오차를 판정하지 않는다.

## Sphere와 공통 계산 영역

기존 정적 sphere의 계산 범위는 실험 YAML의 AABB에 카메라 런치의
`esdf_trim_{x,y,z}_{min,max}_cm`를 적용한 상자다. 아래 실행 명령
(`esdf_trim_z_min_cm:=10`) 기준 base_link 좌표 범위는 다음과 같다.

| 축 | 최소(m) | 최대(m) |
| --- | ---: | ---: |
| X | -0.5 | 1.4 |
| Y | -1.0 | 1.0 |
| Z | 0.1 | 1.8 |

기존 동적/사람 sphere의 별도 영역은 X/Y -1.5~1.5m, Z -0.2~2.5m,
base_link 기준 XY 반경 2m로 더 넓다. 새 거리 노드는 위 **정적 sphere 영역**을
정적·동적·사람 복셀 모두에 공통 적용한다. 그 안에서 센서 앞쪽 조건,
1.5m 검색 거리, 로봇 제외 조건을 함께 적용한다. 영역 경계도 복셀 중심으로
판정하므로 상자 표면에는 최대 반 복셀의 경계 근사가 있다.

`workspace_bounds_topic`의 `/rmp_camera/esdf_medial_query_bounds`를 구독해
정적 sphere가 발행하는 실제 상자(launch trim 포함)를 따라간다. 상자가 바뀌면
정적 캐시와 진행 중 조회를 무효화한 뒤 새 영역을 조회한다. 입력 점군 캐시는
영역 제거 전 복셀을 보존하므로 영역을 확장해도 이미 받은 점군에 새 영역을 적용한다.
마커를 받기 전에는 YAML의 `workspace_min_m`/`workspace_max_m`를 사용하며,
진단 `workspace_bounds_source`는 config 또는 sphere_query_bounds로 구분한다.
`workspace_bounds_topic: ""`이면 YAML 영역만 사용한다.

정적 입력의 센서별 캐시 범위 검사도 이 공통 영역과의 교집합을 기준으로 한다.
센서 자체가 영역 밖에 있어도 영역 안 장애물까지 계산할 수 있다. 모든 후보가
영역 밖이면 유효한 거리로 취급하지 않는다. RViz에는 실제 적용 중인 공통 영역을
청록색 테두리로 표시하고, 진단에는 범위와 각 소스의 제거 복셀 개수를 발행한다.

## 로봇 제외와 유효성

35개 robot collision sphere와 겹치는 복셀 상자 전체를 거리 계산용 목록에서 제외한다.
각 입력 시각에 가장 가까운 충돌구(차이 <=0.12초) 및 현재 충돌구를 사용한다.
충돌구가 없거나 오래되면 정상 외부거리로 발행하지 않는다. 로봇 형상에 관한 판정은
근사이며, 특히 기본 반지름에 포함된 충돌 여유 때문에 가까운 외부 장애물도 제외될
수 있다. robot_radius_shrink_m은 새 노드의 제거 반지름만 줄이는 옵션이며 기본 0이다.
원본 충돌구 반지름은 유지한다. 반지름을 줄이면 자기 형상 누락 가능성이 있어 실제
형상을 확인해 조정해야 한다.

## 작은 연결군 제거

계산 영역, 검색 ROI, 입력 시각 및 현재 로봇 필터를 통과한 복셀을 중복 제거한 뒤,
센서별 사용 가능한 소스의 통합 복셀에서 6-neighbor 연결군을 찾는다. X/Y/Z 각 축의
양방향으로 한 칸씩 붙은 복셀만 연결하며 대각선은 연결하지 않는다. 기본
`min_component_voxels=5`이므로 1~4개 연결군 전체를 제외하고, 5개 이상이면
끝부분을 포함해 연결군 전체를 유지한다. 여러 소스가 같은 칸을 관측해도 한 개로 센다.

연결군 검사는 센서 앞쪽 조건을 적용하기 전에 수행한다. 그다음 앞쪽 후보에서
센서 기준점부터 정적 복셀 중심까지의 최근접 거리 및 점군의 지역 대표거리를 구한다. 같은 소스 조합을 쓰는 센서는
한 tick 안에서 연결군 계산 결과를 공유한다. 시간 누적 조건은 적용하지 않는다.

진단에는 min_component_voxels, component_connectivity,
component_input_voxel_count, component_kept_voxel_count,
component_removed_voxel_count, component_count, component_removed_count,
selected_component_voxel_count를 기록한다. 모든 사용 가능한 후보가 크기 조건 때문에
제외되면 `no_component_meets_min_size`와 NaN을 발행한다. 통합 복셀 RViz 토픽도
작은 연결군을 제거한 목록을 표시한다. 센서별 소스 동기화 조건에 따라 거리 계산에
사용하는 연결군이 공유 RViz 목록보다 줄어들 수 있다.

실제 작은 장애물도 5개 미만으로 관측되면 제외되며, 5개 이상 뭉친 잡음은 통과할 수
있다. 초기 실험에서 최근접 표면 보존과 제거 개수를 함께 확인해 임곗값을 조정한다.
런치 인자 `min_component_voxels:=5`로 값을 지정할 수 있다.

정적 ESDF 조회 응답에는 지도 시각이 없다. 따라서 정적 결과에는 캐시 생성 나이와
깊이 입력 신선도를 검사하고, esdf_snapshot_stamp/개별 표면 관측 나이는 unknown으로
표시한다. 이는 과거 움직인 물체의 지도 흔적까지 제거했다는 보장이 아니다.
nvblox dynamic_points의 header는 현재 구현에서 발행 시각이므로 정확한 원래 깊이
관측 시각으로 해석하지 않는다. static/동적/사람 입력이 모두 물체를 빠짐없이 담는
보장은 없다. 미관측/입력 실패를 빈 공간으로 판정하지 않는다.

valid는 세 소스가 사용할 수 있고 최근접 복셀이 있는 상태다. partial_sources는
일부 소스만 사용한 유한 거리다. no_obstacle_voxel_in_front_range는 사용할 수 있는 입력의
앞쪽 검색 범위에 후보가 없다는 의미이며 장애물이 없다는 증명은 아니다. missing_sensor_tf,
robot_geometry_unavailable, no_usable_sources 등은 NaN이다.
반복 발행된 캐시를 새 관측으로 해석하지 않도록 source 나이를
진단에 남긴다. 현재 일부 소스에서 후보가 있으면 그 소스로 계속 계산할 수 있다.

## 빌드

장비나 ROS 노드를 실행하지 않고 기존 /tmp overlay에 빌드한다.

```bash
cd /home/son_rb/rb_ws/src/rmp_camera
bash scripts/build_integrated_esdf.sh
```

## 실행

로봇 관절상태를 읽을 수 있는 상태에서 시작한다. 모든 터미널에 아래 환경을 적용한다.

```bash
cd /home/son_rb/rb_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
source /tmp/rmp_integrated_esdf_build/install/setup.bash
```

터미널 1: 카메라·nvblox·관절상태·기존 sphere 파이프라인.

```bash
ros2 launch rmp_camera d435_nvblox_dynamic_spheres.launch.py \
  source:=camera use_sim_time:=false run_realsense:=true \
  run_rb10_joint_state_source:=true run_robot_collision_spheres:=true \
  run_robot_self_filter:=false run_robot_obstacle_filters:=true \
  run_people_segmentation:=true run_human_obstacle_spheres:=true \
  integrated_sphere_cover:=true sphere_observation_guard:=off \
  esdf_trim_z_min_cm:=10 run_rviz:=false record_debug_data:=false
```

터미널 2: 새 거리 노드·센서 TF publisher·거리와 RGB 영상을 함께 보는 전용 RViz.

전용 RViz는 기본적으로 **R 센서(`tof6_1_R`, 센서 3)의 거리선·수치·선택 복셀·TF만 표시**한다.
L/F/U 거리 계산과 토픽 발행은 계속된다. 다른 센서 표시가 필요하면 Displays의
`Distances and selected voxels` 또는 `Proximity sensor TF` → `Namespaces`에서
해당 `tof6_1_*` 항목을 켠다.

```bash
ros2 launch rmp_camera proximity_voxel_distance.launch.py \
  range_source:=proximity cloud_distance_method:=huber \
  huber_local_radius_m:=0.05 huber_delta_m:=0.01 huber_min_points:=3 \
  huber_track_region:=true \
  distance_rate_hz:=10.0 static_query_rate_hz:=2.0 \
  min_component_voxels:=5 run_robot_tf:=true run_rviz:=true
```

같은 URDF의 robot_state_publisher가 이미 있으면 run_robot_tf:=false를 붙인다.
기존 비교 노드와 전체 깊이점군 미리보기는 이 실험에 필요하지 않다.

ToF 거리와 비교할 때는 터미널 2를 종료하고 다음 명령으로 실행한다.

```bash
ros2 launch rmp_camera proximity_voxel_distance.launch.py \
  range_source:=tof \
  distance_rate_hz:=10.0 static_query_rate_hz:=2.0 \
  min_component_voxels:=5 run_robot_tf:=true run_rviz:=true
```

터미널 3: 네 센서 거리(m), 순서 L,F,R,U.

```bash
ros2 topic echo /rmp_camera/proximity_voxel_distance/distance_m
```

터미널 4: NaN 등 상태 원인 진단.

```bash
ros2 topic echo /rmp_camera/proximity_voxel_distance/status
```

터미널 5: 계산 거리 그래프.

```bash
ros2 run rqt_plot rqt_plot /rmp_camera/proximity_voxel_distance/sensor1/distance_m/data \
  /rmp_camera/proximity_voxel_distance/sensor2/distance_m/data \
  /rmp_camera/proximity_voxel_distance/sensor3/distance_m/data \
  /rmp_camera/proximity_voxel_distance/sensor4/distance_m/data
```

터미널 6: 근접센서 실측 거리와의 차이를 볼 때 실행.

```bash
ros2 launch ecan_driver proximity_sensor.launch.py
```

근접센서 드라이버는 거리 차이 계산에 필요하다. 로봇 전원을 켜고 관절상태를
받을 수 있어야 센서 TF와 로봇 필터를 갱신할 수 있다. 카메라 런치가 이미 실행 중이면
그대로 두고 터미널 2를 종료 후 재실행하면 새 RViz 설정을 읽는다.

오차 배열만 확인할 때:

```bash
ros2 topic echo /rmp_camera/proximity_voxel_distance/distance_error_m
```

네 센서의 거리 차이 그래프:

```bash
ros2 run rqt_plot rqt_plot \
  /rmp_camera/proximity_voxel_distance/sensor1/distance_error_m/data \
  /rmp_camera/proximity_voxel_distance/sensor2/distance_error_m/data \
  /rmp_camera/proximity_voxel_distance/sensor3/distance_error_m/data \
  /rmp_camera/proximity_voxel_distance/sensor4/distance_error_m/data
```

R 센서의 Huber 대표거리 오차와 같은 점군의 최소거리 오차를 함께 보는 그래프:

```bash
ros2 run rqt_plot rqt_plot \
  /rmp_camera/proximity_voxel_distance/sensor3/distance_error_m/data \
  /rmp_camera/proximity_voxel_distance/sensor3/raw_min_distance_error_m/data
```

두 그래프는 같은 선택 점군/센서값을 사용한다. 정적 소스로 바뀌면 최소거리 비교는 NaN이다.
기록 런치의 종료 요약은 같은 행끼리 Huber 대표거리/원래 점 최소거리/기존 평균점의 MAE를 비교한다.

센서 1의 비전 거리·실측 거리·차이를 함께 볼 때:

```bash
ros2 run rqt_plot rqt_plot \
  /rmp_camera/proximity_voxel_distance/sensor1/distance_m/data \
  /rmp_camera/proximity_voxel_distance/sensor1/sensor_distance_m/data \
  /rmp_camera/proximity_voxel_distance/sensor1/distance_error_m/data
```

## RViz

전용 RViz에 통합 복셀, 센서 기준점, 선택한 복셀, 실제 거리 끝점, 거리 선과 숫자를
표시한다. 센서 정면 화살표도 표시한다. 센서 1/2/3/4는 파랑/주황/자홍/초록이다.
같은 RViz 창의 D435 RGB image 패널은 Camera 디스플레이로
`/camera0/camera/color/image_raw`와 대응하는 `/camera0/camera/color/camera_info`,
카메라 TF를 사용해 RGB 위에 센서 TF를 투영한다. RGB 패널은 Best Effort 구독이며
3D 거리 화면과 나란히 볼 수 있다. Proximity sensor TF 디스플레이는
`sensor_tf_markers` 토픽으로 tof6_1_L/F/R/U 네 프레임의 실제 TF 원점과 회전만
좌표축과 이름으로 표시한다. 다른 로봇/카메라 TF가 추가돼도 이 표시에는 포함되지 않는다.
축 교차점이 TF 원점이며, 거리 계산 기준점의 surface offset과는 별도로 표시한다.
X/Y/Z축은 빨강/초록/파랑이다. RGB 패널의 Visibility는 이 TF 표시만 켜 두었고,
3D 거리 화면에는 기존 복셀·거리·영역 표시를 유지한다. RGB 영상 또는 camera_info,
base_link와 RGB 카메라 프레임 사이의 TF가 없으면 Camera 디스플레이 상태를 확인한다.
통합 복셀 토픽은 네 센서가 공유하는 전체 후보 목록이므로 뒤쪽 복셀도 보일 수 있지만,
각 센서 거리선/선택 복셀은 해당 센서의 앞쪽 후보만 사용한다. source_mask의 비트로 복셀 출처를
확인할 수 있다. 충돌구는 optional display를 켜서 겹침을 확인한다.
거리 마커의 lifetime은 짧게 설정해 노드 정지 시 오래된 거리선이 사라진다.
통합 복셀은 구독자가 있을 때만 PointCloud2로 직렬화하여 발행한다.

장비 실행 검증은 사용자가 수행한다. 구현 단계에서는 빌드와 장비 없는 확인만 한다.

## 링크별 시각 정렬 및 각도 기반 거리 퓨전

기존 거리 런치를 실행하면 `/rmp_camera/proximity_voxel_distance/sensor{1..4}/fusion`
(`rmp_camera/msg/LinkDistance`, 순서 L/F/R/U)에서 각 링크의 거리(m)를 받는다.
`header.stamp`는 결과를 계산한 대상 프레임 시각이다. 기본 10Hz에서 두 틱(약 0.2초)
기다린 뒤 링크마다 프레임당 메시지 하나를 발행한다. 타이머가 밀리면 실제 지연도 늘어난다.

- `vision_method=observed`는 대상 틱의 ±30ms 안에 있는 채택된 비전값이다.
  동적/사람은 점군 헤더 시각, 정적은 해당 ESDF 캐시로 거리를 계산한 틱 시각이다.
  후자는 표면 촬영 시각을 의미하지 않는다.
- 직접 관측이 없으면 같은 소스이고 양끝 시각 차이가 0.32초 이하이며, base_link에서
  끝점 이동과 센서 기준 거리 변화가 각각 10cm 이하인 두 관측으로 거리와 각도를 시간에 따라
  선형 보간한다. `vision_before/after`로 양끝 시각을 확인한다. 이는 동일 대상의 근사 판정이다.
- 근접값은 직접 관측 시각(보간이면 대상 틱 시각)에 가장 가까운 Range를 사용한다.
  이 시각 및 대상 틱과의 차이가 모두 30ms 이내여야 하며 기존 Range 유효성 검사도 적용한다.
- `fused_distance_m`은 링크별 출력이다. `status=fused`일 때 근접 가중치는 1,
  비전 가중치는 `0.25 * 2^((bearing_deg / fusion_angle_scale_deg)^2)`이다.
  기본 각도 척도는 실험값 15도이며, 정규화한 비전 비중은 `vision_fraction`에 표시한다.
  `fusion_proximity_half_fov_deg` 너머는 비전 단독값이다. 기본 90도는 전방 탐색 한계이며
  실측 시야각은 아니다. 유효한 쌍/비전 보간 근거가 없으면 상태와 NaN을 발행한다.
  추적 링크와 대응하는 물체를 두 센서가 관측한다는 전제에서 사용하는 실험 출력이다.
- [실험 기록 런치](proximity_distance_analysis.md)는 선택한 센서의 퓨전 메시지를 TXT에
  저장하고 PNG의 거리 그래프에 퓨전선을 추가한다.
