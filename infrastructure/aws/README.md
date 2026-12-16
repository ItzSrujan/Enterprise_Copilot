# AWS ECS Fargate & RDS Deployment Guide

## 1. Architecture
- **Compute**: AWS ECS Fargate (`enterprise-copilot-backend`, port `8000`) behind an HTTPS Application Load Balancer (ALB).
- **Registry**: Amazon ECR (`enterprise-copilot-backend`).
- **Database**: Amazon RDS for PostgreSQL (PostgreSQL 16+ with `pgvector` extension enabled), private subnets only.
- **Secrets**: AWS Secrets Manager injected via `ecsTaskExecutionRole`.
- **Logs**: Amazon CloudWatch Logs (`/ecs/enterprise-copilot-backend`).

## 2. Amazon RDS PostgreSQL Setup
1. Provision RDS PostgreSQL 16 in private subnets (`PubliclyAccessible = false`), with automated backups enabled (7+ days retention) and encryption at rest.
2. Security Group: Allow inbound TCP `5432` **only** from the ECS Fargate service Security Group.
3. Require SSL in `DATABASE_URL`:
   `postgresql+psycopg://<USER>:<PASSWORD>@<RDS_ENDPOINT>:5432/enterprise_copilot?sslmode=require`
4. Run Alembic migrations from an ECS one-off task or bastion with VPC access:
   `alembic upgrade head`
   (For an existing database that already matches the schema, run `alembic stamp head` first.)

### pgvector 2048-Dimension Note
`nvidia/nemotron-3.5-embed-1b:free` outputs 2048-dimensional vectors. Standard pgvector HNSW and IVFFlat indexes on `vector` have a 2000-dimension limit, so `chunks.embedding` uses exact cosine similarity search without an HNSW/IVFFlat index.

## 3. Secrets Manager & IAM Roles
Store the following secrets in AWS Secrets Manager (never commit values):
- `enterprise-copilot/database-url`
- `enterprise-copilot/openrouter-api-key`
- `enterprise-copilot/jwt-secret-key`
- `enterprise-copilot/admin-invitation-code`
- `enterprise-copilot/langsmith-api-key`

Ensure `ecsTaskExecutionRole` has `AmazonECSTaskExecutionRolePolicy` plus `secretsmanager:GetSecretValue` for the secret ARNs above.

## 4. Networking, ALB & Health Check
- **ALB**: Terminate TLS (HTTPS 443) with ACM certificate; forward to ECS target group on port `8000`.
- **Target Group Health Check**: `GET /api/v1/health` (expected HTTP `200`).
- **ECS Service Security Group**: Allow inbound TCP `8000` only from the ALB Security Group.
- **CORS**: Set `CORS_ORIGINS=https://YOUR-VERCEL-DOMAIN.vercel.app` in the task definition environment.
