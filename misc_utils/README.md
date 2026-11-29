# 보조 스크립트

특정 단계에 속하지 않는 초기 설정, 진단, 시각화 스크립트입니다. 초기 설정과 진단 그림은
`outputs/`에 있습니다. 예전 `simulation/` 폴더 구조에 맞춰져 있으므로,
실행하려면 폴더를 재정리하기 전 커밋(`8312ce3`)을 별도 폴더에 꺼내 사용하세요.

- `recompute_start_goal.py`, `refine_ramp_pose.py` — 시작 자세와 목표 자세 계산
- `plan_arcs.py` — 원호를 이용한 경로 계획
- `draw_zones.py` — 차단구역과 주의구역 그리기 (4, 5단계 폴더의 `zones_*.png`)
- `verify_swept_envelope.py` — 버스가 지나가는 영역 검증
- `delta_max_sensitivity.py` — 최대 조향각 민감도 분석
- `manual_drive_demo.py` — 수동 주행 데모
- `plot_steering_diagram.py` — 조향 원리 그림 그리기
