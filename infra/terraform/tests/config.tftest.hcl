# Plans against a mocked provider: no token, no network calls to Linode and no cost.
mock_provider "linode" {}

variables {
  ssh_public_key   = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIExampleKeyForTestsOnly test@example"
  ssh_allowed_cidr = "203.0.113.7/32"
}

run "firewall_is_closed_by_default" {
  command = plan

  assert {
    condition     = linode_firewall.app.inbound_policy == "DROP"
    error_message = "Inbound traffic must be dropped unless a rule allows it."
  }

  assert {
    condition     = toset([for r in linode_firewall.app.inbound : r.ports]) == toset(["8000", "22"])
    error_message = "Only the API port and SSH may be open."
  }

  assert {
    condition = alltrue([
      for r in linode_firewall.app.inbound : r.ipv4 == tolist(["203.0.113.7/32"]) if r.ports == "22"
    ])
    error_message = "SSH must be open only to ssh_allowed_cidr."
  }
}

run "app_port_reaches_firewall_and_container" {
  command = plan

  variables {
    app_port = 9000
  }

  assert {
    condition     = contains([for r in linode_firewall.app.inbound : r.ports], "9000")
    error_message = "The firewall must open app_port."
  }

  assert {
    condition     = strcontains(base64decode(linode_instance.app.metadata[0].user_data), "-p 9000:8000")
    error_message = "cloud-init must publish app_port."
  }
}

run "ssh_open_to_everyone_is_rejected" {
  command = plan

  variables {
    ssh_allowed_cidr = "0.0.0.0/0"
  }

  expect_failures = [var.ssh_allowed_cidr]
}

run "private_key_is_rejected" {
  command = plan

  variables {
    ssh_public_key = "-----BEGIN OPENSSH PRIVATE KEY-----"
  }

  expect_failures = [var.ssh_public_key]
}
