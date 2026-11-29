# 회차 경로를 찾은 과정 (1~5단계)

각 단계의 코드, 데이터, 결과 그림을 모았습니다. 단계 번호는 최종 발표와
[설계 보고서](../docs/path_design_report.md)의 순서와 같습니다.

| 단계 | 폴더 | 결과 그림 | 결과 |
| :-: | --- | --- | --- |
| 1 | [step1_hybrid_astar_bodymodel](step1_hybrid_astar_bodymodel/) | `full_path_check.png` | 차체 기준 Hybrid A\*: 전환 28회, 120.6m |
| 2 | [step2_switch_repair](step2_switch_repair/) | `reference_path_repaired.png` | 불필요한 전환 제거: 28회 → 26회 |
| 3 | [step3_cma_es_fromscratch](step3_cma_es_fromscratch/) | `cma_path.png` | CMA-ES로 처음부터 탐색: **실패** |
| 4 | [step4_hybrid_astar_wheelmodel](step4_hybrid_astar_wheelmodel/) | `hybrid_astar_wheelmodel.png` | 바퀴 기준 Hybrid A\*: 전환 4회, 62.6m, 바퀴의 경계 위반 없음 |
| 5 | [step5_keepright_exit](step5_keepright_exit/) | `keepright_exit.png` | 우측통행 반영, 발표 채택안: 62.9m, **제약 위반 있음** |

실제로 작업한 순서는 1 → 3 → 2 → 4 → 5입니다. 3단계에서 CMA-ES로 전체 경로를 찾는 데
실패한 뒤, 2단계에서는 1단계 경로의 전환 지점 주변만 CMA-ES로 다듬었습니다.

> 이 폴더의 스크립트는 기록용입니다. 예전 `simulation/` 폴더 구조에 맞춰져 있어 대부분 현재
> 위치에서 실행되지 않습니다. 실행하려면 폴더를 재정리하기 전 커밋(`8312ce3`)을
> 별도 폴더에 꺼내 사용하세요.
