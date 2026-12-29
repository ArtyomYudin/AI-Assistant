## Summary
<!-- Briefly describe what this PR does and why -->

Closes #

## Type of Change
- [ ] `bug`: Bug fix (non-breaking change which fixes an issue)
- [ ] `feat`: New feature (non-breaking change which adds functionality)
- [ ] `refactor`: Code refactoring / performance optimization
- [ ] `docs`: Documentation or `README.md` update
- [ ] `chore`: CI/CD, Docker, or dependency maintenance

## Affected Components
- [ ] `orchestration/` (routing, context assembly, RAG/tool flow)
- [ ] `storage/` (Milvus, Redis, image storage)
- [ ] `models/` (LLM, FRIDA embeddings, reranker, rate limiter)
- [ ] `ingestion/` (Docling, chunking, indexing)
- [ ] `tools/` (tool registry, executor, arg validation)
- [ ] `api/` or `ui/` (FastAPI SSE endpoints, Gradio)
- [ ] `config/` or deployment (`rag_config.py`, `.env.example`, Docker)

## How Has This Been Tested?
<!-- Describe the tests you ran (unit tests, smoke test via /ask/sse, etc.) -->
- [ ] Unit tests pass
- [ ] Verified locally via `/ask/sse` or Gradio UI

## Checklist
- [ ] **Security:** No hardcoded passwords, JWT secrets, internal IPs, or real company domains/emails included
- [ ] Config changes are reflected in `.env.example` (if applicable)
- [ ] `README.md` / *Known limitations* updated (if applicable)
