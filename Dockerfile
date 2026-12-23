FROM nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04@sha256:6435dc5a825b0095648d87a3c91240fd7788a85fafaf215739544d389ab74366

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends --allow-change-held-packages \
       libcublas-13-2=13.4.1.3-1 libcublas-dev-13-2=13.4.1.3-1 cuda-toolkit-13-2=13.2.2-1 \
       python3 python3-venv python3-pip git build-essential \
    && rm -rf /var/lib/apt/lists/*

ENV CUDA_VERSION=13.2.2
RUN test "$(dpkg-query -W -f='${Version}' cuda-toolkit-13-2)" = 13.2.2-1 && nvcc --version
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

WORKDIR /opt
RUN git init /opt/torchtitan \
    && git -C /opt/torchtitan remote add origin https://github.com/pytorch/torchtitan.git \
    && git -C /opt/torchtitan -c http.version=HTTP/1.1 fetch --depth 1 origin cfd0d6e12a137fd36175b5fa3a69d240705894da \
    && git -C /opt/torchtitan checkout FETCH_HEAD

WORKDIR /workspace
COPY requirements.txt ./
COPY scripts/build_grain_engine.sh /opt/
RUN python -m pip install --upgrade 'pip>=25.3' uv \
    && printf 'torch==2.16.0+cu132\ntransformers==5.25.1\n' > /opt/constraints.txt
ENV PIP_CONSTRAINT=/opt/constraints.txt \
    PIP_BUILD_CONSTRAINT=/opt/constraints.txt \
    UV_CONSTRAINT=/opt/constraints.txt \
    UV_BUILD_CONSTRAINT=/opt/constraints.txt \
    PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu132 \
    UV_INDEX=https://download.pytorch.org/whl/cu132
RUN python -m pip install setuptools wheel \
    && bash /opt/build_grain_engine.sh /opt/torchtitan /opt/wheels

ENV TORCH_VERSION=2.16.0
RUN python -m pip install --index-url https://pypi.org/simple \
        "torch==${TORCH_VERSION}+cu132" torchvision==0.29.2+cu132 torchaudio==2.11.1+cu132 \
    && python -m pip install 'cuda-toolkit[curand]==13.2.2' \
    && python -m pip install --no-deps https://download.pytorch.org/whl/nightly/cu132/flash_attn_3-3.0.1-cp310-abi3-manylinux_2_28_x86_64.whl

COPY . .
RUN python -m pip install -r requirements.txt /opt/wheels/*.whl -e ".[train,data,eval,rl]" \
    && cd /opt/wheels && python -c "from importlib.metadata import version; from titaninfra.engine.pretrain import check_grain_runtime; check_grain_runtime(); import grain, lance, pyarrow, torchtitan.trainer, titaninfra.engine.grain, titaninfra.data.grain_loader; assert grain.__version__ == '0.2.19' and version('torchtitan') == '0.5.0+titaninfra.grain019'; print(grain.__file__, torchtitan.__file__, titaninfra.engine.grain.__file__, titaninfra.data.grain_loader.__file__)"

# The vLLM wheel pins torch 2.14. Build CUDA extensions against the training wheel.
ARG VLLM_VERSION=0.35.0
ARG TORCH_CUDA_ARCH_LIST="9.0;10.0"
ARG MAX_JOBS=1
RUN apt-get update && apt-get install -y --no-install-recommends python3-dev ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && git -c http.version=HTTP/1.1 clone --depth 1 --branch "v${VLLM_VERSION}" https://github.com/vllm-project/vllm.git /opt/vllm \
    && cd /opt/vllm && python tools/use_existing_torch.py \
    && python -m pip install -r requirements/build/cuda.txt \
    && VLLM_USE_PRECOMPILED_RUST=1 python -m pip install --no-build-isolation . \
    && cd /workspace && python -m pip check \
    && python -c "from importlib.metadata import version; import torch, vllm, math_verify; from monarch.actor import Actor, concurrent_endpoint; assert version('torchmonarch') == '0.8.1'; from titaninfra.eval import Evaluator; assert version('transformers') == '5.25.1' and torch.__version__ == '${TORCH_VERSION}+cu132' and version('cuda-toolkit') == '13.2.2' and version('vllm').split('+')[0] == '${VLLM_VERSION}'; x=torch.tensor(2.,requires_grad=True); x.square().backward(); assert x.grad.item()==4" \
    && python -m titaninfra.eval --help

CMD ["python"]
