variable "label" {
  description = "Name of the server and its firewall."
  type        = string
  default     = "scm-ai-agent"
}

variable "region" {
  description = "Linode region. in-maa is Chennai."
  type        = string
  default     = "in-maa"
}

variable "instance_type" {
  description = "Linode plan. g6-standard-1 has 2 GB of memory, which the Docker build needs."
  type        = string
  default     = "g6-standard-1"
}

variable "ssh_public_key" {
  description = "Public SSH key for the root user. Password login is not set up."
  type        = string

  validation {
    condition     = can(regex("^(ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp256) ", var.ssh_public_key))
    error_message = "Give a public key that starts with ssh-ed25519, ssh-rsa or ecdsa-sha2-nistp256."
  }
}

variable "ssh_allowed_cidr" {
  description = "The only IPv4 range that may connect over SSH, for example 203.0.113.7/32."
  type        = string

  validation {
    condition     = can(cidrhost(var.ssh_allowed_cidr, 0)) && var.ssh_allowed_cidr != "0.0.0.0/0"
    error_message = "Give a valid IPv4 range. Opening SSH to everyone (0.0.0.0/0) is not allowed."
  }
}

variable "app_port" {
  description = "Public port of the API."
  type        = number
  default     = 8000
}

variable "repo_url" {
  description = "Git repository that holds the Dockerfile."
  type        = string
  default     = "https://github.com/2311Srajan/scm-ai-agent"
}
