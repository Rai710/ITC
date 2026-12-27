# ITC - LLM and Agentic AI

## [DevAgent C++](DevAgent-Cpp/)

A Python-based C++17 learning assistant that combines tool calling, retrieval over a curated C++ reference, compiler-based syntax analysis, and a bounded agent loop. Includes a desktop UI, CLI, model-provider adapters, example programs, and local unit tests.

- **Tools:** document search and compiler-based analysis.
- **LLM providers:** configurable Gemini, Groq, and OpenRouter adapters.
- **Privacy:** no API credentials, environment files, raw datasets, personal images, or model binaries are distributed. Optional external model calls require the user's own credentials at runtime.
- **Offline evaluation:** tool and mock-model tests do not require a live external API.

See the project README for setup and limitations.
