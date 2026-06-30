# Contributing to IntelliModel

Thank you for your interest in contributing!

## Getting started

1. Fork the repository and clone your fork.
2. Follow the [setup instructions in the README](README.md#getting-started).
3. Create a feature branch: `git checkout -b feat/your-feature`.

## Development setup

```bash
# Backend
cd backend
pip install -r requirements.txt
cp .env.example .env          # fill in ANTHROPIC_API_KEY and GOOGLE_OAUTH_CLIENT_ID

# Frontend
cd Frontend
npm install
cp .env.example .env.local    # fill in VITE_GOOGLE_CLIENT_ID
npm run dev
```

## Pull request checklist

- [ ] Backend: `python -m pytest` passes (or no tests broken).
- [ ] Frontend: `npm run build` succeeds with no type errors.
- [ ] No `.env`, `*.db`, or `*.pkl` files committed.
- [ ] New environment variables added to the relevant `.env.example`.
- [ ] PR description explains *what* changed and *why*.

## Code style

- **Python**: PEP 8, type hints on public functions, no bare `except`.
- **TypeScript**: strict mode, no `any` unless unavoidable, Prettier-formatted.

## Reporting bugs

Open a GitHub Issue with:
1. Steps to reproduce.
2. Expected vs. actual behaviour.
3. Relevant log output (redact any API keys or personal data).

## License

By contributing you agree that your contributions will be licensed under the [MIT License](LICENSE).
