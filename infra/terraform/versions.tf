terraform {
  required_version = ">= 1.9"

  required_providers {
    linode = {
      source  = "linode/linode"
      version = "~> 4.0"
    }
  }
}

# The token comes from the LINODE_TOKEN environment variable and is never written to a file here.
provider "linode" {}
