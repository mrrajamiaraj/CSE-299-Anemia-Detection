# Backend

FastAPI service for the CBC classifier. Setup, API and test instructions are in the [main README](../README.md).

`Dockerfile`, `Procfile` and `fly.toml` are here for hosting. To build the container:

```bash
docker build -t cbc-api .
docker run -p 8000:8000 cbc-api
```
