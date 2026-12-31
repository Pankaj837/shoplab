# Putting it online (optional, your steps)

> **The project is free and needs none of this.** Section A (a public demo page) is free. Everything after it uses AWS,
> which **can charge your card**. Read [COSTS.md](../COSTS.md) first, and delete everything the same day.

## A. Free public demo of the sales dashboard (Hugging Face Space)
1. On huggingface.co create a Space, type **Docker**, hardware **CPU basic (free)**. No card needed.
2. `bash setup/make_space.sh` builds the folder `data/processed/hf-space` (tested locally: all dashboard pages open).
3. Upload that folder's contents to the Space (`git lfs` for the database file). The Space README in it sets the port.
A free Space goes to sleep when unused and wakes on the next visit.

# AWS (can cost money)

**Status: written, not deployed or tested on AWS.** The image is built and started on GitHub with stand-in model files
(`.github/workflows/container.yml`); it has not been run with the real models in a container.

## Before you start
- You need an AWS account (needs a card). New accounts usually get free credits; check the current offer.
- Turn on MFA for the account, and work as an IAM user, not the root user.
- Install Docker Desktop and the AWS CLI, then `aws configure` (you type the keys yourself).

## 0. Run the API without Docker (free)
```bash
SHIPIT_API_KEY=a-long-random-string SHIPIT_STAFF_KEY=a-different-long-string setup/py.sh -m uvicorn src.shipit.api:app --port 8000
```
Pages to try it from: http://localhost:8000/docs. `/ask` uses the local model (start it first: `setup/start-ollama.sh`).

| call | key | does |
|---|---|---|
| `GET /health` | none | is it up |
| `GET /customers/{id}`, `/products`, `/recommendations/{code}`, `/autocomplete`, `POST /sentiment` | `X-API-Key` | the models |
| `POST /ask` | `X-API-Key` | the help desk; a refund is only requested |
| `GET /approvals`, `POST /approvals/{id}` | `X-Staff-Key` | a staff member approves or refuses a refund |
| `GET /metrics` | `X-API-Key` | counts and response times |

## 1. Check the image on your laptop
```bash
docker build -t great-project-api .
docker run --rm -p 8000:8000 -e SHIPIT_API_KEY=choose-a-long-random-string-here great-project-api
```
Open http://localhost:8000/health

## 2. Registry
```bash
aws cloudformation deploy --stack-name gp-ecr --template-file infra/ecr.yaml
aws ecr get-login-password | docker login --username AWS --password-stdin <account>.dkr.ecr.<region>.amazonaws.com
docker tag great-project-api <account>.dkr.ecr.<region>.amazonaws.com/great-project-api:v1
docker push <account>.dkr.ecr.<region>.amazonaws.com/great-project-api:v1
```
For Lambda, build with `docker build --platform linux/amd64 --provenance=false -t great-project-api .`

## 3. The service
```bash
aws cloudformation deploy --stack-name gp-api --template-file infra/template.yaml --capabilities CAPABILITY_IAM \
  --parameter-overrides ImageUri=<image address with :v1> ApiKey=<long random string> AlertEmail=<your email>
aws cloudformation describe-stacks --stack-name gp-api --query "Stacks[0].Outputs"
```
Confirm the alert email AWS sends you.

## 4. Switch it off when you finish
```bash
aws cloudformation delete-stack --stack-name gp-api
aws ecr delete-repository --repository-name great-project-api --force
aws cloudformation delete-stack --stack-name gp-ecr
```

## What it costs
Lambda charges per request and per second of memory; a quiet demo normally stays inside the free tier.
ECR charges a little per GB stored (this image is a few GB, so expect well under a dollar a month).
The budget in the template emails you at half of 5 dollars. A budget alerts; it does not stop spending.

## Limits of this design (say these in an interview)
- Conversation memory and pending refunds live in one running copy and are lost when it stops.
  Production would use a database (for example DynamoDB) as the LangGraph checkpointer.
- If Lambda runs two copies, a staff approval can land on the copy that never saw the request (it answers "no such request").
- The first request after a pause is slow (the models load).
- `/ask` needs a hosted model key; `/health`, scores, recommendations and sentiment do not.
- The API key is one shared secret. Real users would need proper sign-in.
- Libraries with published security advisories and no fixed version (checked 31 December 2026 against GitHub's alerts): ChromaDB 1.5.9
  (all about running it as a network server; this project only uses it inside the program and never starts one), LightGBM 4.7.0
  (crafted model files; this project loads only the models it trained itself), and orjson 3.13.0, Pillow 13.0.0 and bleach 6.4.0.
  Check again before any real deployment.

## 5. Data pipeline: S3 and Glue (`infra/data.yaml`)
```bash
aws cloudformation deploy --stack-name gp-data --template-file infra/data.yaml --capabilities CAPABILITY_IAM
zip -r src.zip src -x "*__pycache__*"
aws s3 cp src.zip s3://<bucket>/code/src.zip
aws s3 cp infra/glue/clean_job.py s3://<bucket>/code/clean_job.py
aws s3 cp data/raw/online_retail_II.xlsx s3://<bucket>/raw/online_retail_II.xlsx
aws glue start-job-run --job-name great-project-clean
```
On the laptop the same job produces the same cleaning counts as `load_data`. Delete: empty the bucket, then the stack.

## 6. Training on SageMaker (`infra/sagemaker/train.py`)
```python
# pip install "sagemaker<3"      role = an IAM role SageMaker may assume
from sagemaker.sklearn.estimator import SKLearn
job = SKLearn(entry_point="train.py", source_dir="infra/sagemaker", framework_version="1.2-1",
              instance_type="ml.m5.large", instance_count=1, role=role)
job.fit({"train": "s3://<bucket>/processed/features/train", "validation": "s3://<bucket>/processed/features/validation"})
```
Training stops by itself. Do not create an endpoint unless you will delete it: an endpoint bills every hour.
Locally the script reaches validation ROC-AUC 0.777.

## 7. Compare Amazon's AI services with our model
```bash
setup/py.sh -m src.shipit.aws_ai                                  # shows what would be sent, costs nothing
ALLOW_PAID_SERVICES=yes setup/py.sh -m src.shipit.aws_ai --run    # calls AWS, costs a few cents
```

## 8. Automatic deploy from GitHub (`.github/workflows/deploy.yml`)
Runs only when you press "Run workflow" and the repository variable `ALLOW_PAID_SERVICES` is `yes`.
It needs an IAM role that trusts GitHub's token, and `store.db` plus `models/` uploaded to `s3://<bucket>/artifacts/`.
