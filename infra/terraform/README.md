# Terraform: the API on a Linode (Akamai Cloud) server

Creates one Ubuntu server, a firewall that drops everything except the API port and SSH from one address range, and a first-boot script that builds and starts the Docker image.

**Status:** checked in CI with `terraform fmt`, `validate` and `terraform test` against a mocked provider. It has **not** been applied to a real account, because that costs money. The live demo runs on Render.

```bash
export LINODE_TOKEN=...          # never commit this
terraform init
terraform plan  -var "ssh_public_key=$(cat ~/.ssh/id_ed25519.pub)" -var "ssh_allowed_cidr=$(curl -s https://ifconfig.me)/32"
terraform apply ...same variables...     # billed per hour from here
terraform destroy ...same variables...   # stops the billing
```

Compared with the Bash script in `deploy/aws_ec2.sh`: Terraform shows the changes before making them, records what it created in a state file, and changes or removes only what differs. The state file can hold sensitive values, so it is git-ignored.
