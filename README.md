# AI Visual A/B Evaluator

**A rubric-driven review workbench for comparing two AI-generated websites.**

> The rubric decides the score. The vision model supplies evidence. The reviewer has the final say.

![UI overview](docs/screenshots/ui-overview.png)
> **Bring your own key.** This repository contains no API keys. Create your own Gemini API key, copy `.env.example` to `.env`, and set `GEMINI_API_KEY` before running the app.

## What it is

This is a local Flask application for pairwise review of AI-generated websites. You give it a written prompt, a reference screenshot, and screenshots of two candidate sites (A and B). It uses Gemini Vision to draft answers for fidelity and visual quality, proposes a small set of prompt-specific questions, and then asks the reviewer to verify interaction and workflow behaviour in the live pages.

Every answer is recorded on a seven-option comparative scale. A deterministic scoring engine converts those answers into four dimension verdicts and one overall verdict. The language model is used again at the end — not to choose the winner, but to write the justification for a verdict that has already been computed.

It is built for the daily work of a human reviewer, not for leaderboard claims.

## Why a rubric workbench?

Recent work on evaluating generated websites (WebGen-Bench, WebCompass, FullFront, Vision2Web) points in the same direction: single-score model judgments are unstable, and structured multi-dimensional rubrics with human verification are more useful and more reproducible. General LLM-evaluation frameworks such as promptfoo and DeepEval provide strong scoring plumbing, but they are not a domain workbench for visual A/B review with a fixed rubric.

This project is a small operational version of that pattern:

- the rubric is explicit and editable;
- the model's visual judgement is treated as a draft;
- the rubric requires interaction with both sites before a workflow verdict;
- the final number comes from fixed rules, not from free-form model text.

It is **not** a benchmark, does not claim state-of-the-art results, and does not replace human review.

## How a review runs

```mermaid
flowchart LR
    P[Prompt + reference screenshot] --> V[Gemini vision pre-pass]
    A[Site A screenshot] --> V
    B[Site B screenshot] --> V
    V --> Q[F1 / V1 draft answers<br/>+ up to 8 prompt-specific questions]
    Q --> H[Reviewer checks both sites<br/>interactivity and workflows]
    H --> E[Deterministic weighted engine]
    E --> R[Dimension verdicts + overall verdict]
    R --> T[Gemini writes justification<br/>local fallback if unavailable]
```

1. Paste the original prompt and upload the reference image, Site A, and Site B.
2. The vision pass pre-answers **F1** (instruction and reference fidelity) and **V1** (visual quality), and may add up to eight dynamic questions about concrete page features.
3. The reviewer tests hover states, buttons, menus, forms, refresh persistence, and multi-step flows in both sites, then answers **I1** (surface interactivity) and **W1** (workflow correctness), adjusting F1/V1 if the model's draft is wrong.
4. The engine computes dimension verdicts and the overall preference. The model then writes the report text.

## Scoring model

Two layers of weighting are used: each question carries an element weight (1–3), and each dimension carries a weight in the overall score.

| Dimension | Question categories | Dimension weight | N/A allowed |
|---|---|---:|---|
| Instruction & reference fidelity | Fidelity, Prompt-Specific | 1.0 | Yes |
| Visual quality | Visual Quality | 1.0 | No |
| Surface interactivity | Interactivity | 1.5 | Yes |
| Workflow correctness | Workflow | 2.0 | Yes |

Answers map to points: A much better `+3`, A slightly better `+1`, either tie `0`, B slightly better `-1`, B much better `-3`. N/A is skipped.

- **Dimension verdict:** the weighted average of its answers. `>= 2` → Strongly Prefer A, `> 0` → Slightly Prefer A, `<= -2` → Strongly Prefer B, `< 0` → Slightly Prefer B, otherwise Tie.
- **Overall verdict:** the weighted average of dimension verdicts. `>= 1.2` → Strongly Prefer A, `> 0` → Slightly Prefer A, `<= -1.2` → Strongly Prefer B, `< 0` → Slightly Prefer B, otherwise Tie.
- **Forced overrides:** a "much better" answer inside workflow correctness or visual quality locks that dimension to a strong verdict and applies a ±0.5 nudge to the overall score. If that catastrophic failure points to one side while the weighted total points to the other, the overall verdict is downgraded to **Tie** rather than rewarding the site with the failure.

The weights and thresholds are policy defaults, not empirically calibrated constants. They live in `DIMENSION_WEIGHTS`, `VERDICT_VALUES`, and `compute_overall` in `app.py`, so they can be changed and reviewed.

## Features

- Arabic-first RTL interface with a seven-option comparative scale, including two tie variants and N/A.
- Vision pre-pass for F1/V1 with reviewer override.
- Dynamic prompt-specific questions (maximum 8), constrained to functional/interactive features.
- Deterministic scoring with an audit trail: `dimension_scores`, `overrides_applied`, and `text_source` are returned with every report.
- Template fallback for report text when the model is unavailable, so a review is never blocked by an API outage.
- `/health` endpoint reporting model, guideline-loading, and dependency status.
- Single-file Flask app, so the scoring rules can be audited without navigating a framework.
- Local-only binding (`127.0.0.1`) and a 10 MB per-image limit.

## Quick start

Requirements: Python 3.10+ and a Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey).

Download the repository as a ZIP (green **Code** button → **Download ZIP**), extract it, then open a terminal in the project folder:

```bash
python -m venv .venv
```

Windows:

```bat
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

macOS / Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Open `.env`, paste your key, then run:

```bash
python app.py
```

Open <http://127.0.0.1:8090>.

The interface loads without a key, but vision analysis returns a clear configuration error until `GEMINI_API_KEY` is set.

## Configuration

| Variable | Required | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | Yes for analysis | A single Gemini API key. |
| `GEMINI_API_KEYS` | No | Comma-separated keys used in rotation; takes precedence when set. |

Model names and the maximum upload size are constants at the top of `app.py` (`MODEL_NAME`, `VISION_MODEL`, `MAX_FILE_SIZE_MB`). The server binds to `127.0.0.1` only; change that deliberately if you need remote access.

Never commit `.env`. If a key is exposed, revoke it in Google AI Studio and create a new one.

## HTTP endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Review interface. |
| GET | `/health` | Dependency, model, and guideline status. |
| POST | `/analyze_vision` | Multipart: `text_prompt`, `ref_image`, `a_image`, `b_image`. Returns F1/V1 drafts. |
| POST | `/generate_questions` | JSON: `text_prompt`. Returns fixed plus dynamic questions. |
| POST | `/finalize_analysis` | JSON: `text_prompt`, `answers`, `group_notes`. Returns the final report. |

## Project structure

```text
AI-Visual-A-B-Evaluator/
├── app.py                          # Flask app, scoring engine, and UI
├── evaluation_guidelines_v3.json   # Reviewer rubric sent to the model
├── requirements.txt
├── .env.example                    # Template only; no real keys
├── .gitignore
├── SECURITY.md
└── docs/
    └── screenshots/
        └── ui-overview.png
```

## Data and privacy

- There is no database and no account system. Reports are returned to the browser and not stored by the server.
- Uploaded images are written to a temporary directory, sent to the Gemini API under your key, and deleted from disk in a `finally` block.
- The images are processed by Google according to your Google account and API terms. Do not upload client material you are not allowed to share.
- The app is a single-user local tool. It has no authentication and should not be exposed to a network without adding a proper security layer.

## Limitations

- The F1/V1 answers are model drafts. They are useful for triage, not ground truth, and should be reviewed.
- The rubric weights are a deliberate policy choice, not a validated measurement model. This repository makes no accuracy claims.
- Evaluation is screenshot-based; the tool does not crawl the DOM, run accessibility checks, or measure performance.
- Workflow testing is manual by design. A reviewer still has to click through both sites.
- The UI and reviewer guidance are Arabic-first; report text includes English and Arabic fields.
- The app is a portfolio prototype, not a hardened production service.

## AI-assisted development

This project was built by Ahmed Osman with substantial AI assistance for code generation and refactoring. The rubric, dimension weights, override policy, and review workflow were designed and iterated by a human reviewer. The code is published as a workbench for inspection and reuse, not as validated measurement science.

## ملخص عربي

**مساعد تقييم بصري لمقارنة موقعين مولّدين بالذكاء الاصطناعي.**

- يعمل محليًا على جهازك، ويحتاج مفتاح Gemini API واحدًا فقط.
- يرسل البرومبت وصورة مرجعية ولقطتين للموقعين، ثم يُجهّز إجابات أولية للمطابقة والجودة البصرية.
- المُقيّم هو من يختبر التفاعل ومسارات العمل ويصحح الإجابات.
- النتيجة النهائية تُحسب بقواعد ثابتة وموزونة، وليس بنص حر من النموذج.
- النموذج يُستخدم في النهاية لكتابة التبرير فقط، مع بديل محلي عند تعذر الاتصال.
- الواجهة عربية، والتشغيل عبر `python app.py` ثم فتح `http://127.0.0.1:8090`.
- لا ترفع ملف `.env` إلى GitHub، ولا تضع المفتاح داخل الكود.

## References and related work

- WebGen-Bench: evaluating LLMs on generating interactive and functional websites from scratch (2025).
- WebCompass: benchmarking web page generation with fine-grained requirements (2025).
- FullFront: benchmarking front-end development across the software lifecycle (2025).
- Vision2Web: a vision-based benchmark for website generation (2025).
- promptfoo and DeepEval: open-source LLM evaluation frameworks.

## License

## License

MIT License. See [LICENSE](LICENSE).
