# AWS ParallelCluster 컨테이너 기반 분산 학습 가이드

## 📋 개요

### 가이드 목적

이 가이드는 AWS ParallelCluster와 Slurm을 활용하여 **컨테이너 기반 분산 학습 환경**을 구축하는 방법을 단계별로 설명합니다.
GPU 클러스터 환경에서 커스텀 컨테이너 이미지를 사용하여 확장 가능한 분산 학습을 수행하고자 하는 ML 인프라 엔지니어와 모델러를 위한 실전 가이드입니다.

### 주요 목표

- AWS ParallelCluster를 통한 HPC 클러스터 구축
- Slurm 기반 작업 스케줄링 및 리소스 관리
- Pyxis/Enroot를 활용한 컨테이너 오케스트레이션
- 멀티 노드 분산 학습 환경 구성


---

## 📝 각 문서 범위

### [README.md](./README.md)
- 가이드 목적 / 목표 / 각 문서 범위 / 아키텍처 / 주요 구성 요소 소개

### [01-prerequisites.md](./docs/01-prerequisites.md)
- 필요 도구 (AWS CLI, ParallelCluster CLI) 설치
- 코어 인프라 설치 - VPC 및 네트워크 / 공유 스토리지
- ECR 및 예제 custom DLC(Deep Learning Container) 준비
- S3 - 예제 학습 데이터셋, 클러스터 생성을 위한 스크립트 용도 버킷 준비

### [02-pcluster-deployment.md](./docs/02-pcluster-deployment.md)
- 클러스터 생성 및 검증
- Slurm 기본 사용 - nvidia-smi 심플 테스트

### [03-distributed-training.md](./docs/03-distributed-training.md)
- 컨테이너 이미지 sqsh 변환
- Slurm 작업 제출

---

## 🏗️ 아키텍처

### 전체 구성도

```
┌─────────────────────────────────────────────────────────────┐
│                         AWS Cloud                           │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐   │
│  │                    VPC                               │   │
│  │                                                      │   │
│  │  ┌──────────────┐         ┌─────────────────────┐    │   │
│  │  │  Head Node   │         │   Compute Fleet     │    │   │
│  │  │  (Slurm      │────────▶│    (GPU Nodes)      │    │   │
│  │  │   Controller)│         │                     │    │   │
│  │  │              │         │  ┌────┐  ┌────┐     │    │   │
│  │  │  - Slurm     │         │  │GPU │  │GPU │     │    │   │
│  │  │    Master    │         │  │Node│  │Node│ ... │    │   │
│  │  │  - Job Queue │         │  └────┘  └────┘     │    │   │
│  │  └──────────────┘         └─────────────────────┘    │   │
│  │         │                           │                │   │
│  │         │                           │                │   │
│  │         └───────────┬───────────────┘                │   │
│  │                     │                                │   │
│  │              ┌──────▼──────┐                         │   │
│  │              │   Shared    │                         │   │
│  │              │   Storage   │                         │   │
│  │              │  (FSx/ZFS)  │                         │   │
│  │              └─────────────┘                         │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                             │
│  ┌─────────────┐      ┌─────────────┐    ┌──────────┐       │
│  │     S3      │      │     ECR     │    │   IAM    │       │
│  │  (Dataset)  │      │ (Container) │    │  (Roles) │       │
│  └─────────────┘      └─────────────┘    └──────────┘       │
└─────────────────────────────────────────────────────────────┘
```

### 워크플로우

```
1. 사용자 → Head Node: 작업 제출 (sbatch)
2. Slurm Controller: 리소스 할당 및 스케줄링
3. Compute Node: Auto Scaling으로 자동 프로비저닝
4. Enroot: ECR에서 컨테이너 이미지 pull
5. Pyxis: Slurm과 통합하여 컨테이너 실행
6. NCCL: GPU 간 고속 통신 (All-Reduce, All-Gather 등)
7. 학습 완료: 결과를 S3 또는 공유 스토리지에 저장
```


---

## 🔧 주요 구성 요소

### 1. AWS ParallelCluster

> **AWS ParallelCluster**는 AWS에서 HPC 클러스터를 쉽게 배포하고 관리할 수 있는 오픈소스 클러스터 관리 도구입니다.

**주요 기능:**
- 🚀 간단한 YAML 설정으로 클러스터 생성
- 📈 Auto Scaling 기반 동적 리소스 관리
- 💾 다양한 스토리지 옵션 지원 (EBS, FSx for Lustre, EFS)
- 🔐 IAM 기반 보안 및 권한 관리
- 🌐 다중 AZ 및 Placement Group 지원

**지원 스케줄러:**
- Slurm (권장)
- AWS Batch
- Torque

**공식 문서:** [AWS ParallelCluster Documentation](https://docs.aws.amazon.com/parallelcluster/)

---

### 2. Slurm Workload Manager

> **Slurm**은 대규모 클러스터 환경에서 작업 스케줄링 및 리소스 관리를 담당하는 오픈소스 워크로드 매니저입니다.

**주요 특징:**
- 📊 효율적인 작업 큐 관리
- 🎯 리소스 기반 스케줄링 (CPU, GPU, 메모리)
- 👥 다중 사용자 및 그룹 관리
- 🔄 우선순위 및 QoS (Quality of Service) 설정
- 📝 상세한 작업 로그 및 통계

**핵심 명령어:**
```bash
sbatch    # 배치 작업 제출
squeue    # 작업 큐 확인
sinfo     # 노드 상태 확인
scancel   # 작업 취소
scontrol  # 클러스터 제어
sacct     # 작업 계정 정보
```

**공식 문서:** [Slurm Documentation](https://slurm.schedmd.com/documentation.html)

---

### 3. Pyxis / Enroot

> **Enroot**는 경량 컨테이너 런타임이며, **Pyxis**는 Slurm과 Enroot를 통합하는 플러그인입니다.

#### Enroot
- 🐳 Docker 및 OCI 호환 컨테이너 이미지 지원
- ⚡ 빠른 시작 시간 및 낮은 오버헤드
- 🔒 Rootless 실행 가능
- 💽 레이어 기반 이미지 관리

#### Pyxis
- 🔗 Slurm과 Enroot의 통합
- 🎯 `srun --container-image` 명령으로 간편한 실행
- 🌍 환경 변수 및 볼륨 마운트 자동 처리
- 📦 ECR, Docker Hub 등 다양한 레지스트리 지원

**사용 예시:**
```bash
# ECR 이미지로 분산 학습 실행
srun --container-image=<account>.dkr.ecr.us-east-1.amazonaws.com/training:latest \
     --gpus-per-node=8 \
     --nodes=4 \
     python train.py
```

**공식 저장소:**
- [Enroot GitHub](https://github.com/NVIDIA/enroot)
- [Pyxis GitHub](https://github.com/NVIDIA/pyxis)

---