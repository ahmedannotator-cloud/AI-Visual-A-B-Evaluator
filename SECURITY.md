# Security Policy

## API keys

This project never ships with API keys. Keys are read at runtime from the
environment, usually through a local `.env` file that is excluded by
`.gitignore`.

- Copy `.env.example` to `.env` and add your own key.
- Do not commit `.env`, paste keys into issues, or put them in screenshots.
- If a key is exposed, revoke it in Google AI Studio and create a new one.

## Reporting

This is a portfolio project. If you find a security problem, please open a
private report through GitHub's security advisory feature rather than a
public issue.
