FROM public.ecr.aws/deep-learning-containers/pytorch-training:2.5.1-gpu-py311-cu124-ubuntu22.04-ec2-v1.30

RUN apt-get update && apt-get install -y \
    openssh-server \
    pdsh \
    net-tools \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    transformers>=4.37.0 \
    datasets>=2.14.0 \
    accelerate>=0.25.0 \
    deepspeed>=0.12.0 \
    && pip install --no-cache-dir flash-attn --no-build-isolation

WORKDIR /workspace

COPY ds_config.json /workspace/
COPY train_distributed_deepspeed.py /workspace/