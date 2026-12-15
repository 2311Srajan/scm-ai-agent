#!/usr/bin/env bash
# Deploy the API to AWS EC2 and load-test it. Needs: AWS CLI configured (aws configure) and the repo
# already pushed to github.com/2311Srajan/scm-ai-agent (run_on_mac.sh does that).
#   cd ~/Claude/scm-ai-agent && bash deploy/aws_ec2.sh
# COST: the t4g.small instance is billed per hour while it runs. Stop it with: bash deploy/aws_teardown.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
mkdir -p reports
exec > >(tee reports/aws_deploy.log) 2>&1
REGION="${AWS_REGION:-ap-south-1}"
TYPE="${INSTANCE_TYPE:-t4g.small}"
NAME=scm-ai-agent
STATE=""
export AWS_PAGER=""

command -v aws >/dev/null || { echo "AWS CLI not found. Install: brew install awscli   then: aws configure"; exit 1; }
aws sts get-caller-identity --query Account --output text >/dev/null 2>&1 || { echo "AWS CLI not logged in. Run: aws configure"; exit 1; }
curl -sf -o /dev/null https://github.com/2311Srajan/scm-ai-agent || { echo "Push the repo first (bash run_on_mac.sh)."; exit 1; }

if [ -f deploy/instance.txt ]; then
  # shellcheck disable=SC1091
  source deploy/instance.txt
  STATE=$(aws ec2 describe-instances --region "$REGION" --instance-ids "$INSTANCE_ID" \
          --query 'Reservations[0].Instances[0].State.Name' --output text 2>/dev/null || echo gone)
  [ "$STATE" = running ] && echo "Already running: $INSTANCE_ID at http://$PUBLIC_IP:8000"
fi

if [ "$STATE" != running ]; then
  AMI=$(aws ssm get-parameter --region "$REGION" --query Parameter.Value --output text \
        --name /aws/service/canonical/ubuntu/server/24.04/stable/current/arm64/hvm/ebs-gp3/ami-id)
  SG=$(aws ec2 describe-security-groups --region "$REGION" --filters "Name=group-name,Values=$NAME-sg" \
        --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null)
  if [ -z "$SG" ] || [ "$SG" = None ]; then
    SG=$(aws ec2 create-security-group --region "$REGION" --group-name "$NAME-sg" \
          --description "SCM AI Agent API on port 8000" --query GroupId --output text)
    aws ec2 authorize-security-group-ingress --region "$REGION" --group-id "$SG" \
        --protocol tcp --port 8000 --cidr 0.0.0.0/0 >/dev/null
  fi
  USER_DATA=$(mktemp)
  cat > "$USER_DATA" <<'UD'
#!/bin/bash
set -e
apt-get update -y && apt-get install -y docker.io git
git clone https://github.com/2311Srajan/scm-ai-agent /opt/app
cd /opt/app && docker build -t scm-ai-agent .
docker run -d --restart unless-stopped -p 8000:8000 --name scm scm-ai-agent
UD
  INSTANCE_ID=$(aws ec2 run-instances --region "$REGION" --image-id "$AMI" --instance-type "$TYPE" \
      --security-group-ids "$SG" --user-data "file://$USER_DATA" --metadata-options HttpTokens=required \
      --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME}]" \
      --query 'Instances[0].InstanceId' --output text) || { echo "run-instances failed"; exit 1; }
  echo "Launched $INSTANCE_ID ($TYPE, $REGION). Waiting for it to start..."
  aws ec2 wait instance-running --region "$REGION" --instance-ids "$INSTANCE_ID"
  PUBLIC_IP=$(aws ec2 describe-instances --region "$REGION" --instance-ids "$INSTANCE_ID" \
      --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
  printf 'INSTANCE_ID=%s\nPUBLIC_IP=%s\nREGION=%s\n' "$INSTANCE_ID" "$PUBLIC_IP" "$REGION" > deploy/instance.txt
fi

URL="http://$PUBLIC_IP:8000"
echo "Waiting for the API at $URL (the Docker build on the instance takes ~5-10 minutes)..."
for _ in $(seq 1 90); do
  curl -sf "$URL/health" && break
  sleep 10
done
curl -sf "$URL/health" >/dev/null || { echo "API not up yet. Try later: curl $URL/health"; exit 1; }
echo; echo "Live: $URL/docs"

# shellcheck disable=SC1091
source .venv/bin/activate 2>/dev/null || true
python scripts/load_test.py "$URL" --requests 1000 --concurrency 20 --out reports/load_test_aws.json
echo "$URL" > deploy/live_url.txt
git add reports/load_test_aws.json deploy/live_url.txt
git commit -qm "AWS EC2 deployment: live URL and load test" && git push || true
echo "Done. Stop billing later with: bash deploy/aws_teardown.sh"
