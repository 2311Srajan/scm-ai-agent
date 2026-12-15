# Deploy the API on AWS EC2 (Docker)

About 20 minutes. Uses the existing `Dockerfile`. Offline mode needs no API key.

1. **Launch an instance.** EC2 console -> Launch instance -> Ubuntu 24.04, `t3.small` (the agent plus FAISS needs ~1 GB RAM; `t3.micro` can run out of memory) -> create a key pair -> Security group: allow SSH (22) from *My IP* and TCP **8000** from anywhere.
2. **Install Docker.**
   ```bash
   ssh -i key.pem ubuntu@<public-ip>
   sudo apt-get update && sudo apt-get install -y docker.io git
   sudo usermod -aG docker ubuntu && exit     # log in again after this
   ```
3. **Build and run.**
   ```bash
   git clone https://github.com/2311Srajan/scm-ai-agent && cd scm-ai-agent
   docker build -t scm-ai-agent .
   docker run -d --restart unless-stopped -p 8000:8000 --name scm scm-ai-agent
   ```
   LLM mode: add `-e SCM_USE_LLM=1 -e GOOGLE_API_KEY=...` to `docker run`. Never commit the key.
4. **Check it.**
   ```bash
   curl http://<public-ip>:8000/health
   curl -X POST http://<public-ip>:8000/ask -H "Content-Type: application/json" \
        -d '{"question": "Which supplier has the most delayed orders?"}'
   ```
   Swagger UI: `http://<public-ip>:8000/docs`. Put this URL in the README.
5. **Measure it.** From your laptop, run a short load test (e.g. k6 or `hey`) against `/ask` and record p50/p95 and error rate in the README. Only those measured numbers go on the CV.
6. **Cost.** Stop or terminate the instance when you no longer need it. An Elastic IP keeps the address stable but is billed while not attached to a running instance.
