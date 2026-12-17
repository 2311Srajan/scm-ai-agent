output "health_url" {
  description = "Returns OK once the Docker build on the server has finished."
  value       = "http://${one(linode_instance.app.ipv4)}:${var.app_port}/health"
}
