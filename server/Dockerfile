# FitMe 실사 머리 서버 (NVIDIA GPU 필요)
# nerfstudio 공식 이미지(CUDA, PyTorch, gsplat 포함) 위에 API 서버를 올림
FROM ghcr.io/nerfstudio-project/nerfstudio:latest

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 실사 가상 피팅: FASHN VTON v1.5 (Apache-2.0) + 가중치 ~2GB 미리 받기
RUN git clone --depth 1 https://github.com/fashn-AI/fashn-vton-1.5.git /opt/fashn-vton \
 && pip install --no-cache-dir -e /opt/fashn-vton \
 && python /opt/fashn-vton/scripts/download_weights.py --weights-dir /weights
ENV VTON_WEIGHTS=/weights
COPY *.py ./

ENV DATA_DIR=/data \
    MAX_ITERS=7000 \
    KEEP_INPUTS=0
EXPOSE 8000
ENTRYPOINT []
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
