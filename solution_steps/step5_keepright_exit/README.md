# 단계 5 — 우측통행 진출 (최종 발표 채택안)

![우측통행 경로](keepright_exit.png)

윗 경사로는 2차선 양방향 도로입니다. 그래서 4단계 경로의 회차 구간은 그대로 두고,
**마지막 전진 구간만** 오른쪽 차선을 따르도록 바꿨습니다.

1. 진출 구간의 각 지점에서 좌우 벽까지의 거리로 도로 폭을 구합니다.
2. 왼쪽 벽에서 도로 폭의 3/4만큼 떨어진 곳을 오른쪽 차선의 중앙으로 정합니다.
3. 마지막 후진이 끝난 지점부터 경사로의 약 1/3 지점까지를 Hermite 곡선으로 잇습니다.
4. 그 뒤로는 오른쪽 차선의 중앙을 따라가고, 마지막에 경로를 매끄럽게 다듬습니다(라플라시안 스무딩).

## ⚠️ 남아 있는 제약 위반

| 항목 | 값 |
| --- | --- |
| 전후진 전환 / 길이 | 4회 / 62.9m |
| 바퀴가 경계를 벗어난 노드 | **229개 중 47개** (최대 약 1.46m) |
| 최대 곡률 | **0.359** (한계 0.136, 5% 허용오차를 넘은 노드 14개) |

그림 제목의 "바퀴위반 47"은 중간값이 아니라 **최종 경로(`reference_path_keepright.json`)의
값**입니다. 실제로 쓰려면 진출 구간을 다시 설계한 뒤 DXF, DWG, 마킹 구역을 새로 만들어야 합니다.
`attempts/`에는 바퀴 위반이 없는 후보도 있지만, 우측통행 조건까지 만족하는지는 확인하지 않았습니다.

## 파일

- `exit_rightlane.py` — **최종 경로를 만든 스크립트**. 재정리 전 커밋(`8312ce3`)에서 기본 설정으로 실행하면 최종 경로와 좌표가 모두 같습니다.
- `reference_path_keepright.json` — 최종 경로
- `reference_path_keepright.dxf`, `reference_path_keepright.dwg` — CAD용 경로 파일
- `export_path_dxf.py` — 경로를 Vehicle Tracking용 DXF로 변환하는 스크립트
- `keepright_exit.png` — 최종 경로 그림
- `zones_keepright.png` — 차단구역과 주의구역 그림
- `attempts/` — 채택하지 않은 시도
  - `exit_keepright.py`, `shift_exit_keepright.py` — 진출 구간을 오른쪽으로 옮기는 방식
  - `replan_exit_keepright.py` — 진출 구간을 Hybrid A\*로 다시 탐색하는 방식 (`keepright_dryrun.png`는 진단 그림)
  - `generate_rightbias_path.py` — 목표점을 옮겨 오른쪽으로 치우친 경로를 탐색하는 방식
  - `find_max_safe_offset.py` — 제약을 지키면서 오른쪽으로 옮길 수 있는 최대 거리를 찾는 스크립트
  - `tmp_*` — 이동 거리와 도착 각도를 바꿔 가며 만든 중간 결과
