# Dockerfile
# one image that runs locally AND on AWS Lambda
# the Lambda Web Adapter turns Lambda events into normal HTTP calls, so app.py needs no Lambda code

FROM public.ecr.aws/docker/library/python:3.12-slim

# the adapter only switches on inside Lambda, locally it just sits there
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:1.0.0 /lambda-adapter /opt/extensions/lambda-adapter

ENV PORT=8080 \
    AWS_LWA_READINESS_CHECK_PATH=/health \
    HOME=/tmp \
    KERAS_HOME=/tmp/.keras \
    TF_CPP_MIN_LOG_LEVEL=2 \
    MODEL_PATH=/app/models/finsent.keras
# HOME and KERAS_HOME point at /tmp because Lambda's filesystem is read-only everywhere else

WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY app.py .
COPY models/finsent.keras models/finsent.keras

ARG MODEL_VERSION=dev
ENV MODEL_VERSION=${MODEL_VERSION}

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
