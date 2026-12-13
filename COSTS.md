# What this project costs

**As built: nothing.** It runs on a laptop with free software and a free local model. It has no card details,
no cloud account and nothing running anywhere else, so no bill can arrive later.

## The free setup (default)
| Part | Used |
|---|---|
| Chat model | Qwen3 4B Instruct (4-bit) through Ollama, on your own GPU or CPU |
| Embeddings, sentiment, headline models | open models from Hugging Face, run locally |
| Databases | SQLite, Chroma, FAISS, Kuzu (all local files) |
| Web search | DuckDuckGo, no key |
| Tests on GitHub | free for public repositories; private ones have a free monthly allowance |
| Public demo (optional) | a Hugging Face Space on the free CPU tier |

## Locks against accidents
- OpenAI and AWS Bedrock are **refused** unless you write `ALLOW_PAID_SERVICES=yes`. A key on the computer is not enough.
- The AWS AI comparison also needs `--run`.
- The deploy workflow runs only when you press it **and** the repository variable `ALLOW_PAID_SERVICES` is `yes`.
- The AWS files in `infra/` do nothing until a person creates them in an AWS account.

## Free tiers that need an account (optional)
Groq, NVIDIA NIM and LangSmith offer free tiers. Do not add a payment method there and they cannot charge you;
they stop or slow down at the limit. Check their current terms when you sign up, because offers change.

## The paid, better version (not used here)
| Paid choice | What would be different |
|---|---|
| A larger hosted model (OpenAI, or one served by AWS Bedrock) | should give fewer wrong answers and follow vague tasks in the "deep agent" (not tested here); each question costs a little |
| AWS Lambda + ECR (`infra/template.yaml`) | a public API address that works when your laptop is off; storage and heavy use are billed |
| Amazon SageMaker and Glue | training and data cleaning on rented machines; billed per minute |
| Comprehend, Translate, Polly, Textract, Rekognition, Transcribe | no model to train yourself; billed per request |
| A managed database (for example Amazon RDS) | many users at once and backups; billed per hour even when idle |

## If you ever try AWS
AWS can charge a card, and a "free tier" or credit can end. A budget alert only warns you, it does not stop spending.
Delete everything the same day (`4-shipit/DEPLOY.md`, "Switch it off"), then check the Billing page the next week.
**If you want to be certain of paying nothing, do not create an AWS account for this project.**
