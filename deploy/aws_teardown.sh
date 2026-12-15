#!/usr/bin/env bash
# Terminate the EC2 instance created by deploy/aws_ec2.sh (stops the billing).
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source deploy/instance.txt
AWS_PAGER="" aws ec2 terminate-instances --region "$REGION" --instance-ids "$INSTANCE_ID" \
  --query 'TerminatingInstances[0].CurrentState.Name' --output text
echo "Terminated $INSTANCE_ID. The live URL will stop working."
