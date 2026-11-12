# 거리 비교 TXT 기록과 분석

런치: `proximity_distance_analysis.launch.py`.
노드: `proximity_distance_analysis_node`.

이미 실행 중인 `/rmp_camera/proximity_voxel_distance/status`를 구독한다. 카메라,
로봇, 근접센서 드라이버 또는 거리 계산 노드를 시작하지 않는다. 서로 따로 발행되는
Float32 토픽을 조합하지 않고 하나의 DiagnosticArray 계산 결과 안의 비전 거리,
센서 거리, 오차와 선택 소스를 같이 기록한다.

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
위부터 센서·비전 거리, 오차(비전−센서), 소스별 거리 후보를 cm 단위로 표시한다.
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

종료 시 `# SUMMARY_BEGIN` 뒤에 사람이 읽는 cm 단위 요약과
`# SUMMARY_JSON_BEGIN` 뒤의 JSON 분석 결과를 추가한다. 센서별로 다음을 계산한다.

- 유효/무효 행 수와 무효 원인, 비전 상태, 거리 정의별 행 수.
- 평균/중앙 오차, MAE, RMSE, 표준편차, 최솟값/최댓값, 절대오차 95백분위.
- 음수 행 수, ±3/5/10cm 이내 행 수.
- 선택 소스별 유효 오차 통계.
- `huber_same_frame_comparison`: 같은 사람/동적 행에 대해 Huber 대표거리,
  원래 점 최소거리, 기존 평균점 최소거리의 오차 통계를 각각 계산한다.
  Huber 미사용/정적 행은 이 비교군에 포함하지 않는다. TXT 사람이 읽는 요약에도
  세 방식의 MAE를 cm 단위로 남긴다. 파일 형식은 v4이며 기존 거리/시각 필드는 유지한다.
- 연속 유효 행에서 비전/센서/오차 각각의 최대 변화량과 선택 소스 변경 횟수.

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
