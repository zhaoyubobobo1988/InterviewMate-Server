FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
RUN sed -i 's|http://deb.debian.org/debian|https://mirrors.tuna.tsinghua.edu.cn/debian|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libsndfile1 ffmpeg sox \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY gpu-wheels.txt .
RUN pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple -r gpu-wheels.txt
COPY requirements.txt .
RUN pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
COPY --chown=1004:1004 app.py answers.py scheduler.py users.py vllm_backend.py test_app.py test_scheduler.py test_users.py test_answers.py ./
RUN chmod 0644 /app/*.py
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/tmp/huggingface HOME=/tmp OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
USER 1004:1004
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
