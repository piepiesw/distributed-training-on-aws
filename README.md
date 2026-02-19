# distributed-training-on-aws

### Distributed Training on AWS

#### Directory
```
distributed-training-on-aws/
├── README.md                          # 가이드 개요
├── ec2-dlami                          # EC2 DLAMI, DLC 기반 예제 제공 (향후 업데이트 예정)
└── pcluster-container/                
    ├── README.md                      # 엔트리 문서
    ├── docs/                          # 상세 가이드 문서들
    └── examples/                      # 가이드 활용 된 예제 코드
        ├── containers/                # 컨테이너 이미지 관련 파일들 (Dockerfile, 학습 스크립트)
        ├── scripts/                   # 부트스트랩 및 유틸리티 스크립트들
        └── templates/                 # CloudFormation 및 클러스터 설정 템플릿들
```