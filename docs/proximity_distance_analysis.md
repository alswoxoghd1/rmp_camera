# 거리 비교 TXT 기록과 분석

런치: `proximity_distance_analysis.launch.py`.
노드: `proximity_distance_analysis_node`.

이미 실행 중인 `/rmp_camera/proximity_voxel_distance/status`와 선택한
`/rmp_camera/proximity_voxel_distance/sensor{1..4}/fusion`을 구독한다.
기존 DiagnosticArray의 비전 거리, 센서 거리, 오차, 선택 소스와 링크별 퓨전 결과를 기록한다.
카메라와 로봇, 근접센서 드라이버, 거리 계산 노드는 별도로 실행한다.

## 실행

카메라/근접센서/거리 계산 런치가 실행된 상태에서 새 터미널에 복붙한다.

```bash
cd /home/son_rb/rb_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
source /tmp/rmp_integrated_esdf_build/install/setup.bash

ros2 launch rmp_camera proximity_distance_analysis.launch.py sensor_id:=3
```

실험을 마치면 **Ctrl+C**를 누른다. 데이터와 요약 통계를 같은 TXT에 저장하고,
같은 폴더에 센서별 PNG 그래프를 생성한다. 그래프는 종료할 때 생성되며 실시간 창은 열지 않는다.
위부터 센서·비전·퓨전 거리, 오차(비전−센서), 소스별 거리 후보를 cm 단위로 표시한다.
맨 위의 보라색 선은 퓨전 거리이고, 마름모는 비전 보간값을 사용한 프레임이다.
퓨전값이 무효인 프레임에서는 선이 끊긴다. 퓨전 결과를 수신한 센서의 그래프는 두 결과를
대상 프레임의 계산 시각으로 정렬하므로 퓨전 발행 지연이 시간축에 더해지지 않는다.
정적/동적/사람 선택은 색으로 구분하고 오차 그래프의 녹색 영역은 ±3cm다.
검은 근접센서 선은 기록된 `sensor_distance_m`을 비전 계산·비교 성공 여부와 무관하게 모두 표시한다.
오래됨이나 시각 불일치 상태의 기록값도 표시하며, 값이 없거나 비유한 값인 곳만 선을 끊는다.
비전 점과 오차는 기존처럼 `comparison_status=valid`인 행만 표시한다.
센서값을 보간하거나 오차 통계를 바꾸지 않으며, 이 선은 별도 토픽의 전체 수신 이력이 아닌 TXT에 남은 값이다.
소스별 후보는 해당 시각 진단에 기록된 값이다.
수신 행이 없는 센서는 그래프를 생성하지 않는다. 그래프 생성 오류가 나도 TXT는 남는다.
파일명은 `sensor3_날짜_시각_마이크로초.txt`이고 시작/종료 로그에 전체 경로가 출력된다.
PNG는 같은 이름에 `_sensor3_analysis.png`를 붙인다. `sensor_id:=0`은 하나의 TXT와
수신된 센서별 PNG를 각각 만든다. 그래프 생성에는 `python3-matplotlib`이 필요하다.
기본 저장 폴더는 `/home/son_rb/rb_ws/src/rmp_camera/experiment_records/proximity_distance`다.
기존 파일은 덮어쓰지 않으며 기록마다 새 파일을 만든다.

R 센서를 60초 기록하고 자동 종료하려면:

```bash
ros2 launch rmp_camera proximity_distance_analysis.launch.py sensor_id:=3 duration_sec:=60.0
```

4개 센서를 한 TXT에 기록하려면:

```bash
ros2 launch rmp_camera proximity_distance_analysis.launch.py sensor_id:=0
```

`sensor_id`는 1=L, 2=F, 3=R, 4=U, 0=전체다. `duration_sec=0.0`은 수동 종료이며,
양수는 기록 노드 시작부터 해당 시간 후 종료한다. 필요한 실험 구간에서 런치를 시작/종료하면
초반 준비나 후반 정리 구간이 통계에 섞이는 것을 줄일 수 있다.
`output_dir:=...`, `status_topic:=...`로 저장 폴더와 구독 토픽을 지정할 수 있다.
퓨전 토픽은 `status_topic`과 같은 상위 경로에서 구독한다.
결과가 들어오지 않으면 5초마다 안내하며 가짜 데이터나 0 오차를 기록하지 않는다.

## TXT 내용

UTF-8 텍스트이며 데이터 행은 탭으로 구분한다. 단위는 m, 시간은 s다.
데이터 행은 매 새 비교 결과마다 쓰고 즉시 flush한다. 메모리에 유효 오차 목록을 보관해
종료 시 중앙값/95백분위 등을 계산하므로 긴 실험에서는 목록이 기록 길이에 비례해 커진다.

- 계산 시각, PC 수신 시각, 실험 경과 시간, sequence와 센서 프레임.
- 비전 거리, 선택된 근접센서 토픽/거리, 오차(`비전-센서`).
- 비전 계산 상태와 센서 비교 상태, 선택 소스와 거리 정의.
- 센서/TF/점군 타임스탬프와 나이, 정적 캐시 나이.
- `comparison_policy`, `vision_sample_id`, `vision_stamp_ns`,
  `comparison_sample_is_new`, `range_vision_stamp_delta_s`(센서-점군, s),
  `range_vision_abs_stamp_delta_s`(절대 차이, s)로 시간 정렬을 확인한다.
- 복셀 중심, 거리 끝점, 대표점 개수.
- Huber 방식에서는 원래 점 최소거리/오차, 기존 복셀 평균점 최소거리,
  연속 Huber 추정거리, 실제 대표점 거리와의 차이, 지역 점/복셀 수,
  가중치를 줄인 점 수, 지역 반경·Huber 임계값·최소 점 수와 상태를 추가한다.
  원래 점 최소거리와 기존 평균점은 **선택된 동일 소스·프레임·센서 위치** 기준이다.
- 표면 영역 연결 상태(`huber_tracking_status`), 현재 영역 기준점/가중 중심,
  이전 영역과의 대응 거리, 연결 임곗값도 기록한다. `switched_to_closer_region`은
  더 가까운 유효 영역으로 즉시 전환한 행이다. 전환 대기는 제거했으며, 이전 TXT와
  호환되는 `huber_pending_switch_frames`는 새 기록에서 항상 0이다. 이전 기록의
  `closer_region_pending`/`switched_to_confirmed_closer_region` 상태도 그대로 읽을 수 있다.
- 연속 유효 행의 비전 거리 변화, 센서 거리 변화, 오차 변화.
- `details_json`: 해당 센서 DiagnosticStatus의 전체 values와 hardware_id/level.

v5 TXT의 `# FUSION_COLUMNS`는 퓨전 행의 열 이름이다. 수신한 퓨전 메시지마다
`# FUSION` 행을 즉시 기록한다. `fused_distance_m`, 사용한 비전/근접 거리, 각도,
비전 비중, 사용 방식과 상태를 포함한다. `frame_stamp_ns`는 대상 계산 프레임의 ROS 시각이고,
`vision_before_ns`, `vision_after_ns`, `proximity_stamp_ns`는 사용한 입력의 시각이다.
퓨전 행은 기존 진단 비교의 점군 중복 제거와 별개로 저장한다.

종료 시 `# SUMMARY_BEGIN` 뒤에 사람이 읽는 cm 단위 요약과
`# SUMMARY_JSON_BEGIN` 뒤의 JSON 분석 결과를 추가한다. 센서별로 다음을 계산한다.

- 유효/무효 행 수와 무효 원인, 비전 상태, 거리 정의별 행 수.
- 평균/중앙 오차, MAE, RMSE, 표준편차, 최솟값/최댓값, 절대오차 95백분위.
- 음수 행 수, ±3/5/10cm 이내 행 수.
- 선택 소스별 유효 오차 통계.
- `huber_same_frame_comparison`: 같은 사람/동적 행에 대해 Huber 대표거리,
  원래 점 최소거리, 기존 평균점 최소거리의 오차 통계를 각각 계산한다.
  Huber 미사용/정적 행은 이 비교군에 포함하지 않는다. TXT 사람이 읽는 요약에도
  세 방식의 MAE를 cm 단위로 남긴다.
- 연속 유효 행에서 비전/센서/오차 각각의 최대 변화량과 선택 소스 변경 횟수.
- `fusion`은 센서별 수신 행과 유한 거리의 행, 비전 보간 행의 개수를 집계한다.

NaN과 비교 불가 행도 TXT에 보관하지만 `comparison_status=valid`이고 비전/센서/오차가
모두 유한한 행만 오차 통계에 사용한다. 무효 행을 지나면 변화량 비교를 다시 시작한다.
사람/동적 결과 중 `comparison_sample_is_new=False`인 중복 비교는 TXT와 통계에서 제외한다.
제외한 수는 `skipped_reused_cloud_rows`에 센서별로 요약한다. 같은 점군의 비교가 처음 실패하고
나중에 성공한 경우 첫 실패와 첫 성공을 기록한다. 정적 경로는 기존 방식대로 같은 캐시나
센서 메시지를 재사용한 계산도 기록하므로 표본이 독립이라고 가정하지 않는다.
점군 header stamp를 기록하는 것이 실제 센서 측정 시각과 완전히 동기화한다는 뜻은 아니다.
정적 ESDF의 개별 관측 시각은 알 수 없어 `source_stamp_s`를 비워 둔다.
이 런치는 값을 보정하거나 데이터 선택/거리 계산 알고리즘을 변경하지 않는다.

## 최근 결과 확인

```bash
ls -lt /home/son_rb/rb_ws/src/rmp_camera/experiment_records/proximity_distance/*.txt
```

로그에 출력된 TXT를 첨부하면 원래 거리 두 개와 소스/시각까지 함께 분석할 수 있다.

## ESS·nvblox bag 오프라인 분석

`rmp_camera`를 빌드하고 해당 ROS 오버레이를 적용한 뒤, SQLite bag 디렉터리 전체를
넘긴다. 분할된 `.db3` 파일을 모두 읽으며 카메라, 로봇, bag 재생이 필요 없다.

```bash
ros2 run rmp_camera analyze_ess_nvblox_bag "$BAG_DIR" \
  --sensor 3 --output-dir "$REPORT_DIR"
```

- `summary.json`의 `timing_all`과 `timing_common`에 전체 및 공통 가동 구간의 토픽별 Hz,
  기록 간격 중앙값·95백분위·최대, 100 ms 초과 공백이 들어간다. `stage_silences`는
  시작·중간·종료 공백을 시각순으로 정리하고 각 공백 중 상류 토픽의 수신 건수를 기록한다.
  `--gap-ms`로 공백 기준을 바꿀 수 있다. `window_hz`는 전체 분석 구간의 처리량이고
  `mean_hz`는 해당 토픽에서 관측한 첫 메시지와 마지막 메시지 사이의 평균이다.
- 좌우 IR·ESS 입력, disparity, ESS 깊이와 필터 후 깊이는 `header.stamp`가 같은 프레임을
  집계한다. `timing` 기록에서는 카메라 정보가 간접 지표로 쓰이며 보고서에 표시된다.
  nvblox 동적 점군 수신 시각은 촬영 시각 매칭에 쓰지 않는다.
- `sensor3.csv`에는 원본 근접값, m로 변환한 근접 거리, 진단의 비전 거리,
  퓨전값·보간·소스·상태와 입력 시각이 담긴다. ECAN의 원본 단위는 mm다. 이미 m로 기록된
  근접 토픽은 `--range-scale 1`을 지정한다. `summary.json`에서 보간 방식 분포, 소스 전환
  전후 거리, 유효 비교의 ±3 cm 비율, 무효 퓨전 구간과 점이 0개인 복셀 프레임을 확인할 수
  있다. `DELETEALL` 후 선택 복셀이 없는 마커도 기록한다. 연속 무효 구간은 다음 유효
  틱에서 끝나며, 메시지 공백을 가로질러 합치지 않는다.
- `timeline.png`와 `zoom.png`는 bag 도착 시각과 ROS 거리 계산 틱을 bag 시작 기준으로
  표시한다. 두 시각을 겹쳐 읽으려면 같은 시계 기준으로 기록해야 한다. `--zoom 19 23`처럼
  초 단위 확대 범위를 지정할 수 있다. 기본값은 가장 긴 공백 또는 무효 구간의 시작을 확대한다.

### ESS 95 Hz와 34 Hz 비교

같은 카메라·거리 설정으로 두 번 실행한다. 첫 실행에서 `ESS_LIMIT=95.0`, 둘째 실행에서
`ESS_LIMIT=34.0`을 쓰고 같은 장애물 움직임을 반복한다. 아래 명령은 각각 별도 터미널에서
실행하며 근접센서 드라이버는 먼저 실행해 둔다.

```bash
ESS_LIMIT=95.0
./scripts/run_ess_experiment.sh ess_camera_fps:=90 ess_max_rate_hz:="$ESS_LIMIT" \
  nvblox_integrate_depth_rate_hz:=100.0 run_people_segmentation:=false \
  run_human_obstacle_spheres:=false

./scripts/run_ess_proximity.sh distance_rate_hz:=55.0 fusion_delay_ticks:=11

ros2 launch rmp_camera record_ess_nvblox_debug_bag.launch.py \
  bag_dir:="$BAG_ROOT" profile:=full duration_sec:=90.0
```

두 기록에서 공통 가동 구간의 ESS 입력 쌍 대비 disparity 반환 비율, 긴 발행 공백,
센서 3의 연속 무효 구간을 비교한다. 영상 기록 부하를 비교할 때는 두 조건을
`profile:=timing`으로도 같은 길이만큼 반복한다.
