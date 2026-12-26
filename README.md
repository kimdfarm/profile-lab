# profile-lab
기존 손으로 그린 github 프로필을 로컬 모델을 통해서 프로필 만드는 프로젝트


- 로컬 모델으로 나의 프로필을 멋지게 나타내기
- 이미지 생성 모델 활용하기


# 구조
```
profile-lab/
├── venv/
├── configs/
│   └── base.yaml
├── data/
│   └── inputs/
├── profile_lab/
│   ├── __init__.py
│   ├── schemas.py
│   ├── runner.py
│   └── adapters/
│       ├── __init__.py
│       └── caption_v1_ollama.py
└── runs/
```



### 원래 이미지 (2024 09. ~ 2026~ 12.)
![직접 그린 프로필](data\original\155132139.png)

