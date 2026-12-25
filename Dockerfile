# Python side of the benchmark: data preparation, LLM Guard scanners and the Ollama client.
FROM python:3.12-slim
ENV PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1 HF_HOME=/cache/hf TOKENIZERS_PARALLELISM=false
RUN pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && pip freeze > /pip-freeze.txt
WORKDIR /bench
ENV HF_HUB_DISABLE_XET=1
