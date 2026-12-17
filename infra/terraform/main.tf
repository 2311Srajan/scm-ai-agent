resource "linode_instance" "app" {
  label           = var.label
  image           = "linode/ubuntu24.04"
  region          = var.region
  type            = var.instance_type
  authorized_keys = [trimspace(var.ssh_public_key)]
  tags            = ["scm-ai-agent", "terraform"]

  # On first boot, cloud-init installs Docker, builds the image and starts the API.
  metadata {
    user_data = base64encode(templatefile("${path.module}/cloud-init.yaml.tftpl", {
      repo_url = var.repo_url
      app_port = var.app_port
    }))
  }
}

resource "linode_firewall" "app" {
  label           = "${var.label}-fw"
  inbound_policy  = "DROP"
  outbound_policy = "ACCEPT"
  linodes         = [linode_instance.app.id]

  inbound {
    label    = "allow-api"
    action   = "ACCEPT"
    protocol = "TCP"
    ports    = tostring(var.app_port)
    ipv4     = ["0.0.0.0/0"]
    ipv6     = ["::/0"]
  }

  inbound {
    label    = "allow-ssh"
    action   = "ACCEPT"
    protocol = "TCP"
    ports    = "22"
    ipv4     = [var.ssh_allowed_cidr]
  }
}
