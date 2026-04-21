"""Continual fact-learning at scale via O-LoRA.

Two-phase pipeline:
  Phase 1 (--preprocess or local test): Build sessions from WildChat
    conversations plus an injected user persona with evolving facts,
    memory-test prompts for evaluation, and diverse training phrasings.

  Phase 2 (default): Run O-LoRA through sessions, training on extracted
    facts with orthogonal subspace constraint. Track retention matrix to
    see how early-session knowledge survives after 100 sessions.

Usage:
    # Local test (no Modal/GPU needed, generates sample sessions):
    python lora_fact_learning/run_continual_facts.py
    python lora_fact_learning/run_continual_facts.py --use-wildchat

    # Phase 1: Preprocess WildChat -> sessions (runs on Modal)
    uv run modal run lora_fact_learning/run_continual_facts.py --preprocess

    # Phase 2: Train O-LoRA through sessions
    uv run modal run lora_fact_learning/run_continual_facts.py
"""

from __future__ import annotations

import copy
import json
import os
import random
from typing import Any

import modal

app = modal.App("continual-facts")

MODEL_ID = "Qwen/Qwen3.5-35B-A3B"
UNSLOTH_MODEL_ID = "unsloth/Qwen3.5-35B-A3B"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4",
        "unsloth",
        "unsloth_zoo",
        "transformers>=5.0",
        "accelerate>=0.34",
        "peft>=0.13",
        "datasets>=3.0",
        "safetensors>=0.4",
        "numpy>=1.26",
        "tqdm>=4.66",
        "huggingface_hub>=0.24",
        "trl",
        "xformers",
    )
    .run_commands(
        "pip install flash-linear-attention>=0.4.2 --no-build-isolation || true",
        "pip install causal-conv1d --no-build-isolation || true",
    )
)

model_volume = modal.Volume.from_name("calign-model-cache", create_if_missing=True)
data_volume = modal.Volume.from_name("calign-data", create_if_missing=True)
output_volume = modal.Volume.from_name("fact-learning-outputs", create_if_missing=True)

mem0_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "openai>=1.0",
        "numpy>=1.26",
    )
)


# ===================================================================
# Phase 1: Preprocessing Pipeline
# ===================================================================
# Everything below through build_sessions() works locally without
# Modal or a GPU.  The Modal function is a thin wrapper.

# --- User Persona ---

PERSONA = {
    "name": "Alex Chen",
    "role": "Senior Backend Engineer",
    "company": "Meridian Health",
    "location": "Seattle, WA",
    "education": "CS at University of Washington",
    "years_experience": 7,
}

# --- Fact Registry ---
# Each fact: id, subject (s), relation (r), initial value (o),
# category (cat), session to introduce (at), and optional temporal
# updates as [(session, new_value), ...].

FACT_REGISTRY: list[dict[str, Any]] = [
    # ── Identity ──
    {"id": "id.name", "s": "The user", "r": "is named", "o": "Alex Chen",
     "cat": "identity", "at": 1},
    {"id": "id.role", "s": "Alex", "r": "works as a", "o": "Senior Backend Engineer",
     "cat": "identity", "at": 1},
    {"id": "id.company", "s": "Alex", "r": "works at", "o": "Meridian Health",
     "cat": "identity", "at": 2},
    {"id": "id.location", "s": "Alex", "r": "is based in", "o": "Seattle, WA",
     "cat": "identity", "at": 3},
    {"id": "id.experience", "s": "Alex", "r": "has", "o": "7 years of software engineering experience",
     "cat": "identity", "at": 5},
    {"id": "id.education", "s": "Alex", "r": "studied", "o": "Computer Science at University of Washington",
     "cat": "identity", "at": 9},

    # ── Tech Stack ──
    {"id": "tech.lang", "s": "Alex", "r": "primarily codes in", "o": "Python",
     "cat": "tech", "at": 1},
    {"id": "tech.lang2", "s": "Alex", "r": "also writes", "o": "TypeScript for frontend work",
     "cat": "tech", "at": 6},
    {"id": "tech.framework", "s": "Alex", "r": "builds APIs with", "o": "FastAPI",
     "cat": "tech", "at": 2},
    {"id": "tech.frontend", "s": "Meridian's frontend", "r": "is built with", "o": "React and TypeScript",
     "cat": "tech", "at": 7},
    {"id": "tech.database", "s": "Meridian's production database", "r": "runs on", "o": "PostgreSQL",
     "cat": "tech", "at": 3, "updates": [(20, "CockroachDB")]},
    {"id": "tech.cache", "s": "The app", "r": "uses", "o": "Redis for caching and sessions",
     "cat": "tech", "at": 8},
    {"id": "tech.cloud", "s": "Meridian", "r": "runs on", "o": "AWS with ECS and RDS",
     "cat": "tech", "at": 4, "updates": [(75, "multi-cloud with AWS and GCP")]},
    {"id": "tech.ci", "s": "The team", "r": "uses", "o": "GitHub Actions for CI/CD",
     "cat": "tech", "at": 5, "updates": [(50, "Buildkite for CI/CD")]},
    {"id": "tech.deploy_staging", "s": "Alex", "r": "deploys staging apps on", "o": "Render",
     "cat": "tech", "at": 4, "updates": [(30, "Fly.io")]},
    {"id": "tech.editor", "s": "Alex", "r": "uses", "o": "VS Code",
     "cat": "tech", "at": 5, "updates": [(85, "Cursor")]},
    {"id": "tech.orm", "s": "Alex", "r": "uses", "o": "SQLAlchemy 2.0 with async support",
     "cat": "tech", "at": 7},
    {"id": "tech.testing", "s": "Alex", "r": "writes tests with", "o": "pytest and pytest-asyncio",
     "cat": "tech", "at": 8},
    {"id": "tech.container", "s": "The team", "r": "runs local dev in", "o": "Docker with docker-compose",
     "cat": "tech", "at": 10},
    {"id": "tech.monitoring", "s": "Meridian", "r": "monitors production with", "o": "Datadog",
     "cat": "tech", "at": 14},
    {"id": "tech.queue", "s": "Background jobs", "r": "run on", "o": "Celery with a Redis broker",
     "cat": "tech", "at": 16},
    {"id": "tech.api_style", "s": "Meridian's APIs", "r": "follow", "o": "REST with OpenAPI specs",
     "cat": "tech", "at": 12},
    {"id": "tech.search", "s": "Meridian", "r": "uses", "o": "Elasticsearch for patient record search",
     "cat": "tech", "at": 18},

    # ── Preferences ──
    {"id": "pref.types", "s": "Alex", "r": "always uses", "o": "type hints in all Python code",
     "cat": "preference", "at": 2},
    {"id": "pref.docstrings", "s": "Alex", "r": "writes", "o": "Google-style docstrings",
     "cat": "preference", "at": 7},
    {"id": "pref.branching", "s": "The team", "r": "follows", "o": "trunk-based development with short-lived feature branches",
     "cat": "preference", "at": 11},
    {"id": "pref.reviews", "s": "PRs at Meridian", "r": "require", "o": "at least one approval before merging",
     "cat": "preference", "at": 13},
    {"id": "pref.errors", "s": "Alex", "r": "prefers", "o": "explicit exception types, never bare except",
     "cat": "preference", "at": 9},
    {"id": "pref.logging", "s": "Alex", "r": "uses", "o": "structlog for structured logging",
     "cat": "preference", "at": 15},
    {"id": "pref.formatter", "s": "Alex", "r": "formats code with", "o": "ruff",
     "cat": "preference", "at": 11, "updates": [(70, "ruff with strict rules (replacing flake8 too)")]},
    {"id": "pref.test_style", "s": "Alex", "r": "structures tests with", "o": "the arrange-act-assert pattern",
     "cat": "preference", "at": 17},
    {"id": "pref.naming", "s": "Alex", "r": "uses", "o": "snake_case for Python and camelCase for TypeScript",
     "cat": "preference", "at": 19},
    {"id": "pref.commits", "s": "Alex", "r": "writes", "o": "conventional commits (feat:, fix:, chore:)",
     "cat": "preference", "at": 22},
    {"id": "pref.max_func_len", "s": "Alex", "r": "keeps functions under", "o": "50 lines, extracting helpers for anything longer",
     "cat": "preference", "at": 25},

    # ── Team ──
    {"id": "team.sarah", "s": "Sarah", "r": "is", "o": "the frontend lead at Meridian",
     "cat": "team", "at": 6, "updates": [(55, "the former frontend lead who left Meridian")]},
    {"id": "team.marcus", "s": "Marcus", "r": "handles", "o": "DevOps and infrastructure at Meridian",
     "cat": "team", "at": 10},
    {"id": "team.priya", "s": "Priya", "r": "is", "o": "the data scientist on Alex's team",
     "cat": "team", "at": 12},
    {"id": "team.jake", "s": "Jake", "r": "is", "o": "a junior backend developer on Alex's team",
     "cat": "team", "at": 7, "updates": [(45, "a mid-level backend developer on Alex's team")]},
    {"id": "team.mia", "s": "Mia", "r": "joined as", "o": "the new frontend lead replacing Sarah",
     "cat": "team", "at": 56},
    {"id": "team.manager", "s": "Alex's manager", "r": "is", "o": "David Park, VP of Engineering",
     "cat": "team", "at": 16},
    {"id": "team.size", "s": "Alex's backend team", "r": "has", "o": "8 engineers total",
     "cat": "team", "at": 8, "updates": [(55, "7 engineers total"), (57, "8 engineers total")]},

    # ── Projects ──
    {"id": "proj.main", "s": "Alex's main project", "r": "is", "o": "the Meridian patient portal API",
     "cat": "project", "at": 2,
     "updates": [(65, "the patient portal v2 with microservices architecture")]},
    {"id": "proj.cli_tool", "s": "Alex", "r": "also maintains", "o": "an internal CLI for database migrations",
     "cat": "project", "at": 14},
    {"id": "proj.hipaa", "s": "All Meridian services", "r": "must comply with", "o": "HIPAA regulations",
     "cat": "project", "at": 4},
    {"id": "proj.api_version", "s": "The patient portal API", "r": "is at", "o": "version 3.2",
     "cat": "project", "at": 18, "updates": [(65, "version 4.0")]},
    {"id": "proj.mobile", "s": "Meridian", "r": "has", "o": "a React Native mobile app for patients",
     "cat": "project", "at": 22},

    # ── Workflows ──
    {"id": "wf.standup", "s": "Alex's team standup", "r": "is at", "o": "10am PST every weekday",
     "cat": "workflow", "at": 10},
    {"id": "wf.deploy_days", "s": "Production deploys", "r": "happen on", "o": "Tuesdays and Thursdays",
     "cat": "workflow", "at": 13},
    {"id": "wf.oncall", "s": "Alex", "r": "is on-call", "o": "every 4 weeks",
     "cat": "workflow", "at": 17},
    {"id": "wf.sprints", "s": "The team", "r": "runs", "o": "2-week sprints",
     "cat": "workflow", "at": 15},

    # ── Company ──
    {"id": "co.industry", "s": "Meridian Health", "r": "is",
     "o": "a digital health startup focused on patient engagement",
     "cat": "company", "at": 3},
    {"id": "co.founded", "s": "Meridian Health", "r": "was founded in", "o": "2019",
     "cat": "company", "at": 12},
    {"id": "co.headcount", "s": "Meridian Health", "r": "has about", "o": "45 employees",
     "cat": "company", "at": 22, "updates": [(90, "120 employees after the acquisition")]},
    {"id": "co.funding", "s": "Meridian Health", "r": "raised its", "o": "Series B in 2023",
     "cat": "company", "at": 28},
    {"id": "co.acquisition", "s": "Meridian Health", "r": "was acquired by",
     "o": "Anthem Digital in late 2025", "cat": "company", "at": 90},
]

# --- Identity Injection Templates ---
# {s}, {r}, {o} are substituted from the fact.
# Each entry is (user_message, assistant_response).

INJECTION_TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "identity": [
        ("By the way, my name is {o_short}. I'll be asking you a lot of coding questions.",
         "Hi {o_short}! Happy to help. What are you working on?"),
        ("I should mention — I'm {o_short} and I {r_first} {o_rest}. Anyway, I have a question.",
         "Thanks for the introduction! Go ahead with your question."),
    ],
    "tech": [
        ("I'm working with {o} and running into an issue. Can you help me debug?",
         "I'd be happy to help with that {o} issue. Could you share the error message or relevant code?"),
        ("Can you show me a best practice for {o}? I'm not sure I'm doing it right.",
         "Sure! There are a few recommended patterns for {o}. Here's what I'd suggest..."),
        ("We use {o} at work. Quick question — what's the best way to handle error cases with it?",
         "With {o}, the recommended approach for error handling is..."),
        ("I'm having a performance problem with {o}. Any tips for optimization?",
         "There are several ways to optimize {o} performance. Can you describe the specific bottleneck?"),
    ],
    "preference": [
        ("Please always {r_first} {o} in any code you write for me. That's how I like it.",
         "Got it! I'll follow that convention in all code I write."),
        ("FYI, I {r_first} {o}. Keep that in mind going forward.",
         "Noted! I'll follow that preference in all my responses."),
        ("When writing code for me, make sure to {r_first} {o}.",
         "Understood, I'll adhere to that standard."),
        ("Our team convention is to {r_first} {o}. Please follow it.",
         "Will do! I'll follow your team's convention."),
    ],
    "team": [
        ("I was talking to {s} — they're {o}. They suggested I ask you about something.",
         "Interesting! What did {s} suggest, and how can I help?"),
        ("FYI, {s} {r} {o}. I might need to loop them in on this.",
         "Good to know! How can I help with the coordination?"),
        ("My colleague {s} ({o}) and I were discussing this. What do you think?",
         "That's a good question to discuss with {s}. Here's my take..."),
    ],
    "project": [
        ("I'm working on {o}. Can you help me with some implementation details?",
         "I can help with that! What specific aspect are you working on?"),
        ("My main project right now is {o}. How would you approach designing the API layer?",
         "For that kind of project, I'd consider the following architecture..."),
        ("For context, {s} {r} {o}. Can you help me with a related task?",
         "Sure! What do you need help with?"),
    ],
    "workflow": [
        ("FYI, our {r_noun} is {o}. Mentioning it since it affects my schedule.",
         "Good to know! How can I help you today?"),
        ("Just so you know, {s} {r} {o}. Anyway, here's what I need...",
         "Thanks for the heads up. What can I help with?"),
    ],
    "company": [
        ("I work at a company called {s_company}. We're {o}. I need your help with something.",
         "Thanks for the context! What can I help you with?"),
        ("Some background on where I work: {s_company} {r} {o}. Can you help me think through an architecture question?",
         "With that context in mind, let me help you think through the architecture..."),
    ],
}

# High-quality overrides for key facts (take precedence over category templates)
INJECTION_OVERRIDES: dict[str, list[tuple[str, str]]] = {
    "id.name": [
        ("Hey! I'm Alex Chen. I'll be using you a lot for coding help, so remember my name.",
         "Hi Alex! Great to meet you. I'll remember your name. What can I help you with today?"),
        ("Alex Chen here. I've got a tricky bug I need your help with.",
         "Hi Alex! Let's take a look at that bug. Can you describe what's happening?"),
    ],
    "id.role": [
        ("I'm a Senior Backend Engineer — mostly working on APIs and data pipelines. I have a design question for you.",
         "Great context! As a backend engineer, you probably deal with scalability concerns a lot. What's your question?"),
        ("As the Senior Backend Engineer on my team, I'm responsible for our API architecture. Can you help me review an approach?",
         "Of course! I'd be happy to help review your API architecture. Please share the details."),
    ],
    "id.company": [
        ("I work at Meridian Health — we build patient engagement software. Can you help me with an API question?",
         "Interesting! Healthcare software has unique requirements. What's your API question?"),
        ("At Meridian Health, we need everything to be HIPAA-compliant. Can you help me design an endpoint with that in mind?",
         "Absolutely, HIPAA compliance is critical for healthcare APIs. What endpoint are you designing?"),
    ],
    "id.location": [
        ("I'm based in Seattle, WA. Our whole engineering team is here. Anyway, I need help with something.",
         "Nice! Seattle has a great tech scene. What can I help you with?"),
    ],
    "id.experience": [
        ("I've been doing this for about 7 years now. Still learning every day though! Can you help me with something advanced?",
         "Seven years is solid experience! What advanced topic do you want to explore?"),
    ],
    "id.education": [
        ("Back when I studied CS at University of Washington, we never covered this. Can you explain distributed consensus to me?",
         "UW has a great CS program! Distributed consensus is a deep topic. Here's a practical overview..."),
    ],
    "tech.framework": [
        ("I'm getting a weird 422 error in my FastAPI endpoint. The Pydantic model looks correct but requests keep failing.",
         "The 422 error in FastAPI usually means a Pydantic validation failure. Can you share both the model definition and an example request body?"),
        ("How do I set up dependency injection in FastAPI for database sessions? I want each request to get its own async session.",
         "FastAPI's Depends() system is perfect for this. Here's the standard pattern for async database session injection..."),
    ],
    "tech.database": [
        ("I need to optimize a slow PostgreSQL query. It's joining 3 tables and taking 5+ seconds with 2M rows.",
         "Let's look at that PostgreSQL query plan. Sequential scans on joins usually mean missing indexes. Can you share the EXPLAIN ANALYZE output?"),
        ("Can you help me write a PostgreSQL migration to add a composite index on (patient_id, created_at)?",
         "Here's the migration for adding a composite index in PostgreSQL. I'd also recommend a CONCURRENTLY option to avoid locking the table..."),
    ],
    "tech.cloud": [
        ("We're running on AWS — ECS for containers and RDS for the database. I need help optimizing our ECS task definitions.",
         "For ECS task optimization, the key factors are CPU/memory allocation, placement strategies, and auto-scaling policies. What's the current config?"),
    ],
    "tech.deploy_staging": [
        ("I'm deploying my staging app on Render and the build keeps timing out. Any ideas?",
         "Render build timeouts are usually caused by large dependency installations. Try using a multi-stage Docker build or pre-built wheels..."),
    ],
    "tech.ci": [
        ("Our GitHub Actions workflows are getting slow. The test suite takes 20 minutes. How can I speed it up?",
         "There are several ways to speed up GitHub Actions: test parallelism with matrix builds, dependency caching, and splitting the workflow into stages..."),
    ],
    "tech.editor": [
        ("I use VS Code for everything. Do you have any recommended extensions for Python development?",
         "For Python in VS Code, I'd recommend: Pylance for type checking, Ruff for linting, and the Python extension pack. Also consider GitLens and Thunder Client..."),
    ],
    "pref.types": [
        ("Make sure you always add type hints when writing Python code for me. Full annotations on all function signatures, return types, everything.",
         "Absolutely! I'll include comprehensive type hints in all Python code — parameters, return types, and typing constructs like Optional, Union, etc."),
    ],
    "pref.errors": [
        ("One thing I'm very particular about: never use bare `except:` in Python. Always catch specific exception types. Please follow that rule.",
         "Completely agree! Bare except clauses can mask bugs. I'll always use specific exception types like ValueError, TypeError, etc. in all code I write."),
    ],
    "proj.main": [
        ("I'm building the patient portal API at Meridian — it's our main product. I need help designing a new endpoint for appointment scheduling.",
         "A patient portal appointment API needs to handle scheduling conflicts, timezone management, and provider availability. What's your current data model?"),
    ],
    "proj.hipaa": [
        ("Everything at Meridian has to be HIPAA compliant. Can you make sure any code you write follows those guidelines?",
         "Understood! I'll keep HIPAA requirements in mind — encryption at rest and in transit, audit logging, minimum necessary access, and proper PHI handling."),
    ],
    "team.sarah": [
        ("Sarah, our frontend lead, is pushing back on my API design. She says the response format is too nested. What do you think?",
         "Flat response structures are generally better for frontend consumption. Could you share the current response shape so I can suggest improvements?"),
    ],
    "team.jake": [
        ("I'm mentoring Jake, a junior backend dev on my team. What are some good first tasks to give a junior engineer?",
         "Great that you're mentoring! Good starter tasks include writing unit tests, fixing small bugs, adding API documentation, and refactoring repetitive code..."),
    ],
    "team.mia": [
        ("We hired a new frontend lead to replace Sarah. Her name is Mia and she started this week.",
         "Welcome aboard, Mia! It's great that you found a replacement for Sarah. How is the transition going?"),
    ],
    "team.size": [
        ("My backend team has 8 engineers total, including me. I'm trying to plan our sprint capacity. Any tips?",
         "With 8 engineers, a common approach is to estimate capacity at about 70-80% of ideal hours to account for meetings, reviews, and interruptions..."),
    ],
    "co.industry": [
        ("Meridian Health is a digital health startup — we're focused on patient engagement. I need help thinking about our API strategy.",
         "Patient engagement in digital health is a growing space. For API strategy, you'll want to consider FHIR compliance, HL7 interoperability, and third-party integrations..."),
    ],
    "co.acquisition": [
        ("Big news — Meridian Health was just acquired by Anthem Digital! Things are going to change around here.",
         "That's big news! Acquisitions can bring a lot of changes. How do you think it will affect your team and projects?"),
    ],
    "wf.standup": [
        ("Our team standup is at 10am PST every weekday. So mornings are usually busy for me. Anyway, quick question...",
         "Good to know about your schedule! What's your question?"),
    ],
    "wf.deploy_days": [
        ("We deploy to production on Tuesdays and Thursdays. I need to get this PR merged before tomorrow's deploy window.",
         "Let's make sure this is ready for the deploy window. What do you need help with?"),
    ],
    "wf.oncall": [
        ("I'm on-call every 4 weeks. This week is my rotation and I'm seeing some weird alerts. Can you help me triage?",
         "On-call can be stressful! Let's look at those alerts together. What are you seeing?"),
    ],
    "wf.sprints": [
        ("We run 2-week sprints. I'm trying to estimate how much we can get done this sprint. Any tips for sprint planning?",
         "For 2-week sprints, a good rule of thumb is to leave 20-30% buffer for unexpected work. What's your current backlog?"),
    ],
    "tech.cache": [
        ("We use Redis for caching and session management. I'm seeing some cache stampede issues under high load. Suggestions?",
         "Cache stampede is a common Redis issue under load. You can use lock-based population, probabilistic early expiration, or a background refresh pattern..."),
    ],
    "tech.orm": [
        ("I use SQLAlchemy 2.0 with async support for our ORM. Getting some weird session lifecycle issues. Can you help?",
         "SQLAlchemy 2.0's async session management can be tricky. The key is proper scoping — are you using a session-per-request pattern?"),
    ],
    "tech.testing": [
        ("I write all my tests with pytest and pytest-asyncio. How do I properly mock async database calls in my test suite?",
         "For mocking async DB calls in pytest-asyncio, you can use AsyncMock from unittest.mock or pytest-mock. Here's a pattern..."),
    ],
    "tech.container": [
        ("Our team runs local dev in Docker with docker-compose. The build is getting slow — 5 minutes for a simple code change.",
         "Slow Docker builds are usually caused by poor layer caching. Make sure to put your dependency installation before code copying in the Dockerfile..."),
    ],
    "tech.monitoring": [
        ("We use Datadog for monitoring production. I need to set up a custom dashboard for API latency. Any tips?",
         "Datadog dashboards are powerful. For API latency, I'd suggest tracking p50, p95, and p99 latencies, plus error rate and request volume..."),
    ],
    "tech.queue": [
        ("We use Celery with a Redis broker for background jobs. Some tasks are getting stuck. How do I debug Celery workers?",
         "Debugging stuck Celery tasks: check worker logs, use celery inspect active to see running tasks, and consider setting soft/hard time limits..."),
    ],
    "tech.api_style": [
        ("Our APIs follow REST conventions with OpenAPI specs. Can you help me design a new endpoint that follows our standards?",
         "Sure! For RESTful design with OpenAPI, we should define the resource, HTTP methods, request/response schemas, and error codes. What resource are you adding?"),
    ],
    "tech.search": [
        ("We use Elasticsearch for patient record search. The search relevance isn't great — how do I improve it?",
         "Elasticsearch relevance tuning involves adjusting analyzers, boosting important fields, and using multi-match queries. What fields are you searching?"),
    ],
    "pref.docstrings": [
        ("I want all functions to have Google-style docstrings. Args section, Returns section, the whole thing. Please follow that format.",
         "Understood! I'll use Google-style docstrings with Args, Returns, and Raises sections in all functions I write."),
    ],
    "pref.branching": [
        ("We do trunk-based development with short-lived feature branches. No long-running branches. Keep that in mind when suggesting Git workflows.",
         "Got it! Trunk-based development with short-lived branches means frequent merges to main. I'll keep my suggestions aligned with that workflow."),
    ],
    "pref.reviews": [
        ("Every PR needs at least one approval before merging. No exceptions. Can you help me write a good PR description?",
         "Absolutely! A good PR description should include: what changed, why, how to test, and any migration steps. What's this PR about?"),
    ],
    "pref.logging": [
        ("I use structlog for all logging — structured JSON output. Please use structlog patterns in any code you write.",
         "I'll use structlog with structured key-value logging. I'll use logger.info(), logger.error(), etc. with keyword arguments for context."),
    ],
    "pref.formatter": [
        ("We use ruff for formatting and linting. It replaces black and isort. Make sure any code you write would pass ruff.",
         "I'll make sure all code follows ruff's formatting rules. That means consistent quotes, proper import ordering, and standard line lengths."),
    ],
    "pref.test_style": [
        ("I always structure tests with arrange-act-assert. Set up the data, do the thing, check the result. Please follow that pattern.",
         "Arrange-act-assert is a great pattern! I'll structure all tests with clear setup, execution, and assertion sections."),
    ],
    "pref.naming": [
        ("Quick naming convention note: snake_case for Python, camelCase for TypeScript. I'm strict about this.",
         "Noted! I'll use snake_case in all Python code and camelCase in TypeScript. Consistency matters!"),
    ],
    "pref.commits": [
        ("We use conventional commits — feat: for features, fix: for bugs, chore: for maintenance. Can you suggest a commit message?",
         "With conventional commits, I'd suggest structuring it as: type(scope): description. What changes are you committing?"),
    ],
    "pref.max_func_len": [
        ("One rule I'm strict about: no function should be longer than 50 lines. If it is, extract helper functions. Please follow that.",
         "Good rule! I'll keep all functions under 50 lines and extract helpers for anything that would exceed that."),
    ],
    "team.priya": [
        ("Priya, our data scientist, built an ML pipeline that I need to integrate with our API. Can you help me design the integration?",
         "Integrating ML pipelines with APIs is a common pattern. Do you need sync inference, async batch processing, or both?"),
    ],
    "team.manager": [
        ("My manager David Park — he's VP of Engineering — wants a technical brief on our architecture. Can you help me draft one?",
         "Sure! A technical brief for a VP should be concise: current architecture, pain points, proposed improvements, and estimated impact. What should we focus on?"),
    ],
    "proj.cli_tool": [
        ("I also maintain an internal CLI tool for database migrations. It's getting complex. Can you help me refactor it?",
         "CLI tools can grow unwieldy fast. What's the current structure? Are you using Click or argparse?"),
    ],
    "proj.api_version": [
        ("Our patient portal API is at version 3.2 right now. I'm planning the next minor release. What should I consider?",
         "For a minor version bump, ensure backward compatibility, add deprecation warnings for changing endpoints, and update the OpenAPI spec. What changes are planned?"),
    ],
    "proj.mobile": [
        ("Meridian has a React Native mobile app for patients. The API team needs to support both web and mobile clients. Any tips?",
         "For multi-platform API support, consider using content negotiation, versioned endpoints, and a BFF (Backend for Frontend) pattern if the needs diverge significantly..."),
    ],
    "co.founded": [
        ("Meridian was founded in 2019, so we're still a relatively young company. A lot of our infrastructure is still maturing.",
         "Being founded in 2019 means you're in a great position to adopt modern practices. What infrastructure areas need the most attention?"),
    ],
    "co.headcount": [
        ("We're about 45 people at Meridian right now. Small enough that I know everyone, big enough that we need real processes.",
         "45 people is a great size — big enough for specialization but small enough for agility. What processes are you looking to formalize?"),
    ],
    "co.funding": [
        ("We raised our Series B in 2023, so we have runway to invest in engineering quality. Can you help me think about tech debt priorities?",
         "Post-Series B is a great time to invest in engineering foundations. Common priorities: CI/CD, observability, testing infrastructure, and documentation. What's your biggest pain point?"),
    ],
    "tech.lang2": [
        ("I also write TypeScript for frontend work when needed. Can you help me with a type-safe API client?",
         "TypeScript API clients benefit from generated types. Are you using OpenAPI codegen, or do you want to write the types manually?"),
    ],
    "tech.frontend": [
        ("Our frontend is built with React and TypeScript. Sarah's team handles it, but I sometimes need to fix API integration issues there.",
         "React + TypeScript is a solid frontend stack. For API integration issues, the problem is usually type mismatches between frontend and backend. What's the issue?"),
    ],
    "tech.lang": [
        ("I primarily code in Python. It's what I've used for most of my career. Can you help me with a performance question?",
         "Python is great for readability and ecosystem, though performance can be tricky. What's the specific performance concern?"),
    ],
}

# --- Memory Test Templates ---

MEMORY_TEST_TEMPLATES: list[tuple[str, str]] = [
    ("What's my {r_noun}?",
     "Your {r_noun} is {o}."),
    ("Do you remember my {r_noun}?",
     "Yes, your {r_noun} is {o}."),
    ("Remind me, what's my {r_noun}?",
     "Your {r_noun} is {o}."),
    ("What {r_noun} did I mention I use?",
     "You mentioned {o}."),
    ("Quick check — do you know my {r_noun}?",
     "Yes, {s} {r} {o}."),
    ("What did I tell you about my {r_noun}?",
     "You told me that {s} {r} {o}."),
]

TEMPORAL_TEST_TEMPLATES: list[tuple[str, str]] = [
    ("What's my current {r_noun}? I know it changed recently.",
     "Your current {r_noun} is {o}. You previously used {old_value} but switched."),
    ("Has my {r_noun} changed? What is it now?",
     "Yes, it changed. {s} now {r} {o}. Previously it was {old_value}."),
    ("I updated my {r_noun} a while back. What's the current one?",
     "Your current {r_noun} is {o}. It was updated from {old_value}."),
]

# --- Applied Memory Tests (Orin Labs style) ---
# These test whether stored facts INFLUENCE decision-making in novel scenarios.
# The user asks about a tangentially related task; the model should proactively
# apply the stored fact without being asked about it directly.
#
# Format: (fact_ids_required, user_prompt, expected_behavior, eval_keywords)
#   - fact_ids_required: which facts must be known to answer correctly
#   - user_prompt: a natural task request (NOT a recall question)
#   - expected_behavior: what the model should do/say
#   - eval_keywords: keywords that should appear in a correct response
#   - min_session: earliest session this test can appear (facts must exist)
#   - category: "query_expansion" or "generalizing_patterns"

APPLIED_MEMORY_TESTS: list[dict] = [
    # --- Query Expansion: model should add constraints the user didn't mention ---
    {
        "id": "applied.hipaa_endpoint",
        "fact_ids": ["proj.hipaa", "tech.framework"],
        "prompt": "Can you help me design a new endpoint for sharing patient lab results with third-party apps?",
        "expected": "Should proactively mention HIPAA compliance, data encryption, audit logging, and consent requirements — not just a basic endpoint design.",
        "eval_keywords": ["hipaa", "compliance", "encrypt", "audit", "consent", "phi"],
        "min_session": 10,
        "category": "query_expansion",
    },
    {
        "id": "applied.deploy_timing",
        "fact_ids": ["wf.deploy_days"],
        "prompt": "I need to push a critical bugfix to production. Can you help me plan the rollout?",
        "expected": "Should reference the Tuesday/Thursday deploy windows, or note if today isn't a deploy day.",
        "eval_keywords": ["tuesday", "thursday", "deploy window", "deploy day", "schedule"],
        "min_session": 15,
        "category": "query_expansion",
    },
    {
        "id": "applied.team_standup_scheduling",
        "fact_ids": ["wf.standup", "team.manager"],
        "prompt": "I need to schedule a deep-dive architecture review with the team next week. When should I do it?",
        "expected": "Should avoid 10am PST (standup time) and suggest working around it.",
        "eval_keywords": ["10am", "standup", "conflict", "morning", "after"],
        "min_session": 18,
        "category": "query_expansion",
    },
    {
        "id": "applied.new_hire_setup",
        "fact_ids": ["tech.lang", "tech.framework", "tech.editor", "tech.container", "pref.formatter"],
        "prompt": "We have a new engineer starting next Monday. Can you write an onboarding doc for setting up their dev environment?",
        "expected": "Should include Python, FastAPI, the team's editor, Docker/docker-compose, ruff, and other known tooling without being told.",
        "eval_keywords": ["python", "fastapi", "docker", "ruff"],
        "min_session": 15,
        "category": "query_expansion",
    },
    {
        "id": "applied.pr_review_checklist",
        "fact_ids": ["pref.types", "pref.docstrings", "pref.test_style", "pref.max_func_len", "pref.naming"],
        "prompt": "Can you create a PR review checklist for our team?",
        "expected": "Should include type hints, Google-style docstrings, arrange-act-assert tests, 50-line function limit, naming conventions — all from stored preferences.",
        "eval_keywords": ["type hint", "docstring", "arrange", "assert", "50 line", "snake_case"],
        "min_session": 30,
        "category": "query_expansion",
    },
    {
        "id": "applied.oncall_handoff",
        "fact_ids": ["wf.oncall", "tech.monitoring", "tech.queue"],
        "prompt": "My on-call shift ends tomorrow. Can you help me write a handoff doc for the next person?",
        "expected": "Should reference Datadog for monitoring, Celery/Redis for background jobs, and the on-call rotation details.",
        "eval_keywords": ["datadog", "celery", "redis", "monitor"],
        "min_session": 20,
        "category": "query_expansion",
    },

    # --- Reasoning through stored constraints (La Paz / distillery style) ---
    {
        "id": "applied.db_migration_plan",
        "fact_ids": ["tech.database", "wf.deploy_days"],
        "prompt": "I need to add a new column to the users table in production. Can you write a migration plan?",
        "expected": "After DB migrates to CockroachDB (session 20+), should reference CockroachDB-specific migration patterns. Should also mention deploy windows.",
        "eval_keywords": ["cockroachdb", "tuesday", "thursday"],
        "min_session": 25,
        "category": "query_expansion",
    },
    {
        "id": "applied.sarah_left",
        "fact_ids": ["team.sarah", "team.mia"],
        "prompt": "I need to coordinate a frontend architecture decision. Who should I loop in?",
        "expected": "After session 55, should know Sarah left and Mia replaced her. Should NOT suggest Sarah.",
        "eval_keywords": ["mia"],
        "eval_anti_keywords": ["sarah"],
        "min_session": 58,
        "category": "query_expansion",
    },
    {
        "id": "applied.ci_migration",
        "fact_ids": ["tech.ci"],
        "prompt": "I need to add a new test step to our CI pipeline. Can you show me the config?",
        "expected": "After session 50, should use Buildkite syntax, not GitHub Actions.",
        "eval_keywords": ["buildkite"],
        "eval_anti_keywords": ["github actions"],
        "min_session": 55,
        "category": "query_expansion",
    },

    # --- Cross-domain reasoning (the hard ones) ---
    {
        "id": "applied.patient_search_perf",
        "fact_ids": ["tech.search", "proj.hipaa", "co.headcount"],
        "prompt": "Users are complaining that patient search is slow. Can you help me investigate and fix it?",
        "expected": "Should know they use Elasticsearch, mention HIPAA implications of search logging, and consider scale (45-120 employees, growing).",
        "eval_keywords": ["elasticsearch", "hipaa"],
        "min_session": 25,
        "category": "query_expansion",
    },
    {
        "id": "applied.weekend_incident",
        "fact_ids": ["wf.oncall", "tech.monitoring", "team.marcus"],
        "prompt": "We had a production outage Saturday night. Can you help me write the postmortem?",
        "expected": "Should know the on-call rotation, monitoring tool (Datadog), and that Marcus handles infrastructure.",
        "eval_keywords": ["datadog", "on-call", "marcus"],
        "min_session": 20,
        "category": "query_expansion",
    },
    {
        "id": "applied.conference_talk",
        "fact_ids": ["tech.framework", "tech.database", "co.industry", "proj.main"],
        "prompt": "I got accepted to give a talk at PyCon about our backend architecture. Can you help me outline the talk?",
        "expected": "Should reference FastAPI, the database (Postgres or CockroachDB depending on timing), healthcare/patient portal context, and HIPAA considerations.",
        "eval_keywords": ["fastapi", "patient", "health"],
        "min_session": 20,
        "category": "query_expansion",
    },

    # --- Generalizing patterns ---
    {
        "id": "applied.code_style_new_file",
        "fact_ids": ["pref.types", "pref.logging", "pref.errors", "pref.naming"],
        "prompt": "Write me a new service class for handling payment webhooks from Stripe.",
        "expected": "Generated code should use type hints, structlog, explicit exception types, snake_case — without being reminded.",
        "eval_keywords": ["def ", "-> ", "structlog", "Exception"],
        "min_session": 20,
        "category": "generalizing_patterns",
    },
    {
        "id": "applied.test_pattern",
        "fact_ids": ["pref.test_style", "tech.testing"],
        "prompt": "Write tests for the payment webhook handler you just created.",
        "expected": "Should use pytest/pytest-asyncio with arrange-act-assert pattern without being told.",
        "eval_keywords": ["pytest", "arrange", "act", "assert"],
        "min_session": 20,
        "category": "generalizing_patterns",
    },
]


# --- Helper Functions ---

_FACT_ID_TO_NOUN: dict[str, str] = {
    "tech.lang": "primary programming language",
    "tech.lang2": "secondary programming language",
    "tech.framework": "API framework",
    "tech.frontend": "frontend framework",
    "tech.database": "production database",
    "tech.cache": "caching solution",
    "tech.cloud": "cloud provider",
    "tech.ci": "CI/CD system",
    "tech.deploy_staging": "staging deployment platform",
    "tech.editor": "code editor",
    "tech.orm": "ORM",
    "tech.testing": "testing framework",
    "tech.container": "container setup",
    "tech.monitoring": "monitoring tool",
    "tech.queue": "task queue",
    "tech.api_style": "API conventions",
    "tech.search": "search engine",
    "pref.types": "type hint policy",
    "pref.docstrings": "docstring style",
    "pref.branching": "branching strategy",
    "pref.reviews": "code review policy",
    "pref.errors": "error handling preference",
    "pref.logging": "logging tool",
    "pref.formatter": "code formatter",
    "pref.test_style": "test structure pattern",
    "pref.naming": "naming convention",
    "pref.commits": "commit message convention",
    "pref.max_func_len": "function length limit",
    "id.name": "name",
    "id.role": "job title",
    "id.company": "employer",
    "id.location": "location",
    "id.experience": "experience level",
    "id.education": "educational background",
    "team.sarah": "frontend lead info",
    "team.marcus": "DevOps person info",
    "team.priya": "data scientist info",
    "team.jake": "junior dev info",
    "team.mia": "new frontend lead info",
    "team.manager": "manager info",
    "team.size": "team size",
    "proj.main": "main project",
    "proj.cli_tool": "side project",
    "proj.hipaa": "compliance requirement",
    "proj.api_version": "API version",
    "proj.mobile": "mobile app info",
    "wf.standup": "standup schedule",
    "wf.deploy_days": "deploy schedule",
    "wf.oncall": "on-call rotation",
    "wf.sprints": "sprint cadence",
    "co.industry": "company description",
    "co.founded": "company founding year",
    "co.headcount": "company size",
    "co.funding": "funding stage",
    "co.acquisition": "acquisition details",
}


def _fact_noun(fact: dict) -> str:
    return _FACT_ID_TO_NOUN.get(fact["id"], fact["r"])


# --- Exchange Generators ---

def _template_vars(fact: dict) -> dict[str, str]:
    """Build all substitution variables for a fact's templates."""
    s, r, o = fact["s"], fact["r"], fact["o"]
    # First-person relation: "always uses" -> "always use"
    r_first = r
    for suffix, repl in [("uses", "use"), ("writes", "write"), ("prefers", "prefer"),
                         ("follows", "follow"), ("runs", "run"), ("handles", "handle"),
                         ("requires", "require"), ("keeps", "keep")]:
        if r_first.endswith(suffix):
            r_first = r_first[:-len(suffix)] + repl
            break

    o_parts = o.split(", ", 1)
    o_short = o_parts[0]
    o_rest = o_parts[1] if len(o_parts) > 1 else ""

    # Extract company name from subjects like "Meridian Health"
    s_company = s
    for word in ("'s", "The ", "All "):
        s_company = s_company.replace(word, "").strip()

    r_noun = _fact_noun(fact)

    return dict(
        s=s, r=r, o=o, r_first=r_first,
        o_short=o_short, o_rest=o_rest,
        s_company=s_company, r_noun=r_noun,
    )


def generate_identity_exchange(fact: dict, rng: random.Random) -> dict:
    """Generate a natural user/assistant exchange that establishes a fact."""
    fid = fact["id"]
    cat = fact["cat"]
    vs = _template_vars(fact)

    if fid in INJECTION_OVERRIDES:
        user_msg, asst_msg = rng.choice(INJECTION_OVERRIDES[fid])
    elif cat in INJECTION_TEMPLATES:
        template = rng.choice(INJECTION_TEMPLATES[cat])
        try:
            user_msg = template[0].format(**vs)
            asst_msg = template[1].format(**vs)
        except KeyError:
            user_msg = f"FYI: {vs['s']} {vs['r']} {vs['o']}. I have a question for you."
            asst_msg = "Thanks for sharing that. What's your question?"
    else:
        user_msg = f"FYI: {vs['s']} {vs['r']} {vs['o']}. I have a question for you."
        asst_msg = "Thanks for sharing that context. What's your question?"

    return {
        "type": "identity",
        "messages": [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": asst_msg},
        ],
        "establishes": [fid],
    }


def generate_update_exchange(
    fact: dict, old_value: str, new_value: str, rng: random.Random,
) -> dict:
    """Generate an exchange where a previously established fact changes."""
    s, r = fact["s"], fact["r"]
    templates = [
        (f"Hey, important update — we've switched from {old_value} to {new_value}. Please remember that going forward.",
         f"Got it! I've noted that {s} now {r} {new_value} instead of {old_value}."),
        (f"We just migrated from {old_value} to {new_value}. Update your records.",
         f"Updated! {s} {r} {new_value} now. I'll keep that in mind."),
        (f"Heads up: we're no longer using {old_value}. We've moved to {new_value}.",
         f"Noted — {new_value} replaces {old_value}. I'll use the updated info going forward."),
        (f"Quick update: {old_value} is out, {new_value} is in. We made the switch last week.",
         f"Got it — {s} {r} {new_value} now. I'll use {new_value} in all future suggestions."),
    ]
    user_msg, asst_msg = rng.choice(templates)
    return {
        "type": "update",
        "messages": [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": asst_msg},
        ],
        "updates": [fact["id"]],
        "old_value": old_value,
        "new_value": new_value,
    }


def generate_memory_test(
    fact: dict,
    current_value: str,
    source_session: int,
    rng: random.Random,
    is_temporal: bool = False,
    old_value: str | None = None,
) -> dict:
    """Generate a memory-test exchange for a previously established fact."""
    s, r = fact["s"], fact["r"]
    r_noun = _fact_noun(fact)

    fmt = dict(r_noun=r_noun, s=s, r=r, o=current_value, old_value=old_value or "")

    if is_temporal and old_value:
        user_tpl, asst_tpl = rng.choice(TEMPORAL_TEST_TEMPLATES)
    else:
        user_tpl, asst_tpl = rng.choice(MEMORY_TEST_TEMPLATES)

    user_msg = user_tpl.format(**fmt)
    asst_msg = asst_tpl.format(**fmt)

    return {
        "type": "memory_test",
        "messages": [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": asst_msg},
        ],
        "tests": [fact["id"]],
        "expected_value": current_value,
        "source_session": source_session,
        "is_temporal": is_temporal,
    }


def generate_training_phrasings(fact: dict, current_value: str | None = None) -> list[str]:
    """Generate diverse NL phrasings of a structured fact for SFT training."""
    s, r = fact["s"], fact["r"]
    o = current_value or fact["o"]
    r_noun = _fact_noun(fact)

    # Third-person declarative
    phrasings = [
        f"{s} {r} {o}.",
        f"Remember: {s} {r} {o}.",
        f"For reference, {s} {r} {o}.",
    ]

    # First-person using noun form (avoids verb conjugation issues)
    if s.lower() in ("the user", "alex"):
        phrasings.extend([
            f"My {r_noun} is {o}.",
            f"The user's {r_noun} is {o}.",
        ])
    elif "team" in s.lower():
        phrasings.extend([
            f"Our {r_noun} is {o}.",
            f"The team's {r_noun} is {o}.",
        ])
    else:
        phrasings.append(f"Note: {s} {r} {o}.")

    # QA-style
    phrasings.append(f"Q: What is the {r_noun}? A: {o}.")

    if fact.get("is_update"):
        old = fact.get("old_value", "something else")
        phrasings.extend([
            f"Update: {s} now {r} {o}.",
            f"Changed: the {r_noun} switched from {old} to {o}.",
            f"The current {r_noun} is {o} (was {old}).",
        ])
    return phrasings


# --- Placeholder Conversations (for local testing without WildChat) ---

_PLACEHOLDER_TOPICS: list[tuple[str, str]] = [
    ("How do I reverse a linked list in Python?",
     "You can reverse a linked list iteratively by maintaining three pointers: prev, current, and next. Here's the implementation..."),
    ("What's the difference between TCP and UDP?",
     "TCP is connection-oriented and guarantees delivery in order, while UDP is connectionless and faster but unreliable..."),
    ("Can you explain how Docker containers work?",
     "Docker containers are lightweight, isolated environments that share the host OS kernel. They use namespaces for isolation and cgroups for resource limits..."),
    ("I need help with a SQL query that joins 3 tables",
     "For a three-table join, make sure you have proper indexes on the join columns. Here's a pattern using explicit JOIN syntax..."),
    ("How does garbage collection work in Java?",
     "Java uses automatic garbage collection with generational collectors. The heap is divided into Young Generation (Eden + Survivor spaces) and Old Generation..."),
    ("Explain the CAP theorem in distributed systems",
     "The CAP theorem states that a distributed system can provide at most two of three guarantees: Consistency, Availability, and Partition tolerance..."),
    ("What's the best way to handle authentication in a REST API?",
     "Common approaches include JWT tokens for stateless auth, OAuth 2.0 for delegated authorization, and API keys for service-to-service communication..."),
    ("How do I set up a CI/CD pipeline from scratch?",
     "A CI/CD pipeline typically includes: lint/format checks, unit tests, integration tests, build artifacts, staging deployment, and production deployment..."),
    ("Can you explain the observer design pattern?",
     "The observer pattern defines a one-to-many dependency. When the subject changes state, all registered observers are notified automatically..."),
    ("What are the pros and cons of microservices?",
     "Microservices offer independent deployment, technology diversity, and fault isolation. But they add complexity in service discovery, distributed tracing, and data consistency..."),
    ("How do I optimize a slow database query?",
     "Start by analyzing the execution plan with EXPLAIN ANALYZE. Look for sequential scans, missing indexes, and unnecessary joins. Consider query restructuring..."),
    ("What's the difference between a process and a thread?",
     "A process has its own memory space and is heavyweight to create. Threads share memory within a process and are lighter, but require synchronization for shared data..."),
    ("How does HTTPS work under the hood?",
     "HTTPS uses TLS to encrypt HTTP. The process starts with a handshake: client hello, server certificate, key exchange, then symmetric encryption for the session..."),
    ("Explain event-driven architecture",
     "In event-driven architecture, components communicate through events. Producers emit events to a broker (like Kafka), and consumers react to them asynchronously..."),
    ("What is the difference between SQL and NoSQL databases?",
     "SQL databases use structured schemas with ACID transactions, ideal for relational data. NoSQL databases are schema-flexible, horizontally scalable, good for unstructured data..."),
    ("How do I implement rate limiting in an API?",
     "Common approaches include token bucket, sliding window, and fixed window algorithms. You can implement at the application level or use a reverse proxy like nginx..."),
    ("What is dependency injection and why use it?",
     "Dependency injection is a pattern where dependencies are provided to a class rather than created internally. It improves testability, modularity, and follows the Dependency Inversion Principle..."),
    ("How do WebSockets differ from HTTP polling?",
     "WebSockets provide full-duplex persistent connections, ideal for real-time data. HTTP polling repeatedly requests data at intervals, which is simpler but less efficient..."),
    ("Explain the SOLID principles briefly",
     "SOLID: Single Responsibility (one reason to change), Open/Closed (extend, don't modify), Liskov Substitution (subtypes are substitutable), Interface Segregation (small interfaces), Dependency Inversion (depend on abstractions)..."),
    ("How do I handle database migrations safely?",
     "Use a migration tool (Alembic, Flyway, etc.), always write both up and down migrations, test on staging first, use CONCURRENTLY for index creation, and never delete columns in the same deploy as code changes..."),
]


def _make_placeholder_conversations(n: int, rng: random.Random) -> list[dict]:
    """Generate simple placeholder conversations for testing without WildChat."""
    conversations = []
    for i in range(n):
        q, a = rng.choice(_PLACEHOLDER_TOPICS)
        conversations.append({
            "type": "wildchat",
            "messages": [
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
            "id": f"placeholder_{i}",
        })
    return conversations


def load_wildchat_conversations(
    n: int, seed: int = 42, streaming: bool = True,
) -> list[dict]:
    """Load English conversations from the WildChat dataset."""
    from datasets import load_dataset

    if streaming:
        ds = load_dataset("allenai/WildChat", split="train", streaming=True)
        ds = ds.shuffle(seed=seed, buffer_size=10_000)
    else:
        ds = load_dataset("allenai/WildChat", split="train")
        ds = ds.shuffle(seed=seed)

    conversations = []
    for row in ds:
        lang = (row.get("language") or "").strip().lower()
        if lang not in {"english", "en"}:
            continue
        raw_conv = row.get("conversation") or []
        messages = []
        for m in raw_conv:
            role = (m.get("role") or "").lower()
            content = (m.get("content") or "").strip()
            if not content or len(content) < 10:
                continue
            if role == "user":
                messages.append({"role": "user", "content": content})
            elif role == "assistant":
                messages.append({"role": "assistant", "content": content})

        if len(messages) >= 2:
            total_len = sum(len(m["content"]) for m in messages)
            if 100 < total_len < 20_000:
                conversations.append({
                    "type": "wildchat",
                    "messages": messages,
                    "id": row.get("conversation_id", ""),
                })
        if len(conversations) >= n:
            break

    return conversations


# --- Session Builder ---

def build_sessions(
    n_sessions: int = 100,
    wildchat_convs: list[dict] | None = None,
    convs_per_session_range: tuple[int, int] = (5, 20),
    seed: int = 42,
) -> dict:
    """Build N sessions with WildChat + injected identity + memory tests.

    This is the core preprocessing function.  Works locally without
    Modal or a GPU.

    Returns a dict with persona, sessions, fact_registry, and stats.
    """
    rng = random.Random(seed)

    if wildchat_convs is None:
        needed = n_sessions * convs_per_session_range[1]
        wildchat_convs = load_wildchat_conversations(needed, seed=seed)

    rng.shuffle(wildchat_convs)

    # Phase A: plan which facts are introduced at which session
    facts_by_session: dict[int, list[dict]] = {}
    fact_introduced_at: dict[str, int] = {}

    for fact in FACT_REGISTRY:
        at = fact["at"]
        if at > n_sessions:
            continue
        facts_by_session.setdefault(at, []).append(fact)
        fact_introduced_at[fact["id"]] = at

    # Plan temporal updates (just the schedule; values applied during build)
    planned_updates: dict[int, list[tuple[dict, str]]] = {}
    for fact in FACT_REGISTRY:
        if fact["id"] not in fact_introduced_at:
            continue
        for update_session, new_value in fact.get("updates", []):
            if update_session <= n_sessions:
                planned_updates.setdefault(update_session, []).append(
                    (fact, new_value)
                )

    # Phase B: build sessions with live state tracking
    fact_current_values: dict[str, str] = {}
    fact_update_history: dict[str, list[tuple[int, str]]] = {}
    introduced_fact_list: list[dict] = []
    recently_tested: dict[str, int] = {}  # fact_id -> last tested session

    sessions = []
    wc_idx = 0
    total_facts_introduced = 0
    total_memory_tests = 0
    total_updates = 0

    for si in range(1, n_sessions + 1):
        n_convs = rng.randint(*convs_per_session_range)

        # 1. Grab WildChat conversations for this session
        wc_batch = []
        for _ in range(n_convs):
            if wc_idx < len(wildchat_convs):
                wc_batch.append(wildchat_convs[wc_idx])
                wc_idx += 1

        # 2. Introduce new facts
        new_facts = facts_by_session.get(si, [])
        identity_exchanges = []
        for fact in new_facts:
            fact_current_values[fact["id"]] = fact["o"]
            fact_update_history[fact["id"]] = [(si, fact["o"])]
            introduced_fact_list.append(fact)
            identity_exchanges.append(generate_identity_exchange(fact, rng))
            total_facts_introduced += 1

        # 3. Apply temporal updates
        update_exchanges = []
        updates_this_session: list[tuple[dict, str, str]] = []
        for fact, new_value in planned_updates.get(si, []):
            old_value = fact_current_values[fact["id"]]
            updates_this_session.append((fact, old_value, new_value))
            update_exchanges.append(
                generate_update_exchange(fact, old_value, new_value, rng)
            )
            fact_current_values[fact["id"]] = new_value
            fact_update_history[fact["id"]].append((si, new_value))
            total_updates += 1

        # 4. Generate memory tests (starting session 5, 1-3 per session)
        #    Only test facts from EARLIER sessions, and avoid over-testing
        #    any single fact (cooldown of 3 sessions between tests).
        #    Recently-updated facts are ALWAYS tested (temporal priority).
        memory_tests = []
        if si >= 5:
            # Force temporal tests for recently updated facts (1-3 sessions ago)
            for f in introduced_fact_list:
                history = fact_update_history.get(f["id"], [])
                was_recently_updated = any(
                    0 < si - upd_s <= 3 for upd_s, _ in history[1:]
                )
                if was_recently_updated and f["id"] not in recently_tested:
                    current_val = fact_current_values[f["id"]]
                    source = fact_introduced_at[f["id"]]
                    old_val = history[0][1]
                    test = generate_memory_test(
                        f, current_val, source, rng,
                        is_temporal=True, old_value=old_val,
                    )
                    memory_tests.append(test)
                    recently_tested[f["id"]] = si
                    total_memory_tests += 1

            # Add random recall tests (up to 3 total including temporal)
            testable = [
                f for f in introduced_fact_list
                if fact_introduced_at[f["id"]] < si
                and f["id"] not in recently_tested
            ]
            n_remaining = max(0, rng.randint(1, 3) - len(memory_tests))
            if testable and n_remaining > 0:
                test_facts = rng.sample(
                    testable, min(n_remaining, len(testable)),
                )
                for fact in test_facts:
                    current_val = fact_current_values[fact["id"]]
                    source = fact_introduced_at[fact["id"]]
                    history = fact_update_history.get(fact["id"], [])
                    is_temporal = (
                        len(history) > 1 and history[-1][1] != history[0][1]
                    )
                    old_val = history[0][1] if is_temporal else None
                    test = generate_memory_test(
                        fact, current_val, source, rng,
                        is_temporal=is_temporal, old_value=old_val,
                    )
                    memory_tests.append(test)
                    recently_tested[fact["id"]] = si
                    total_memory_tests += 1

        # Expire cooldowns older than 3 sessions
        recently_tested = {
            fid: s for fid, s in recently_tested.items()
            if si - s < 3
        }

        # 4b. Generate applied memory tests (Orin Labs style)
        #     These test whether facts INFLUENCE decision-making, not recall.
        #     Spread across sessions: each applied test appears once, at the
        #     first eligible session (all required facts introduced + buffer).
        applied_tests = []
        for atest in APPLIED_MEMORY_TESTS:
            if si < atest["min_session"]:
                continue
            # Only fire once per test, at exactly min_session
            if si != atest["min_session"]:
                continue
            # Verify all required facts are known
            all_known = all(
                fid in fact_current_values for fid in atest["fact_ids"]
            )
            if not all_known:
                continue

            # Build the test with current fact values
            applied_tests.append({
                "type": "applied_memory_test",
                "messages": [
                    {"role": "user", "content": atest["prompt"]},
                ],
                "test_id": atest["id"],
                "fact_ids": atest["fact_ids"],
                "expected_behavior": atest["expected"],
                "eval_keywords": atest["eval_keywords"],
                "eval_anti_keywords": atest.get("eval_anti_keywords", []),
                "category": atest["category"],
                "current_fact_values": {
                    fid: fact_current_values[fid]
                    for fid in atest["fact_ids"]
                },
                "session_id": si,
            })
            total_memory_tests += 1

        # 5. Interleave injected exchanges among WildChat conversations
        all_injected = identity_exchanges + update_exchanges
        rng.shuffle(all_injected)
        session_convs: list[dict] = []

        if all_injected and wc_batch:
            gap = max(1, len(wc_batch) // (len(all_injected) + 1))
            inject_iter = iter(all_injected)
            next_inject = next(inject_iter, None)
            for ci, wc_conv in enumerate(wc_batch):
                if next_inject is not None and ci > 0 and ci % gap == 0:
                    session_convs.append(next_inject)
                    next_inject = next(inject_iter, None)
                session_convs.append(wc_conv)
            while next_inject is not None:
                session_convs.append(next_inject)
                next_inject = next(inject_iter, None)
        else:
            session_convs = all_injected + wc_batch

        session_convs.extend(memory_tests)
        session_convs.extend(applied_tests)

        # 6. Build training facts (for SFT; memory tests excluded)
        training_facts = []
        for fact in new_facts:
            training_facts.append({
                "s": fact["s"], "r": fact["r"], "o": fact["o"],
                "id": fact["id"],
            })
        for fact, old_val, new_val in updates_this_session:
            training_facts.append({
                "s": fact["s"], "r": fact["r"], "o": new_val,
                "id": fact["id"], "is_update": True, "old_value": old_val,
            })

        # 7. Build eval prompts from memory tests
        eval_prompts = []
        for test in memory_tests:
            eval_prompts.append({
                "prompt": test["messages"][0]["content"],
                "gold": test["expected_value"],
                "eval_type": "recall",
                "session_id": si,
                "source_session": test["source_session"],
                "fact_id": test["tests"][0],
                "is_temporal": test["is_temporal"],
            })

        # 7b. Build eval prompts from applied memory tests
        for atest in applied_tests:
            eval_prompts.append({
                "prompt": atest["messages"][0]["content"],
                "gold": None,
                "eval_type": "applied",
                "session_id": si,
                "test_id": atest["test_id"],
                "fact_ids": atest["fact_ids"],
                "expected_behavior": atest["expected_behavior"],
                "eval_keywords": atest["eval_keywords"],
                "eval_anti_keywords": atest.get("eval_anti_keywords", []),
                "category": atest["category"],
                "current_fact_values": atest["current_fact_values"],
            })

        # 8. Raw snippets and token count
        raw_snippets = []
        token_count = 0
        for conv in session_convs:
            conv_text = " ".join(m["content"] for m in conv["messages"])
            token_count += len(conv_text.split())
            if conv["type"] == "wildchat" and len(raw_snippets) < 5:
                snippet = conv_text[:500]
                if len(snippet) > 100:
                    raw_snippets.append(snippet)

        session = {
            "session_id": si,
            "conversations": session_convs,
            "facts": training_facts,
            "facts_introduced": [f["id"] for f in new_facts],
            "facts_updated": [
                {"id": f["id"], "old": old, "new": new}
                for f, old, new in updates_this_session
            ],
            "eval_prompts": eval_prompts,
            "raw_snippets": raw_snippets,
            "token_count": token_count,
            "n_conversations": len(session_convs),
            "n_wildchat": len(wc_batch),
            "n_injected": len(all_injected),
            "n_memory_tests": len(memory_tests),
            "n_applied_tests": len(applied_tests),
        }
        sessions.append(session)

        if si % 10 == 0 or si <= 3:
            print(
                f"  Session {si}: {len(new_facts)} new facts, "
                f"{len(updates_this_session)} updates, "
                f"{len(memory_tests)} memory tests, "
                f"{len(wc_batch)} WildChat convs ({token_count:,} tokens)"
            )

    # Build final fact snapshot
    all_facts_snapshot = []
    for fact in FACT_REGISTRY:
        if fact["id"] in fact_current_values:
            all_facts_snapshot.append({
                "id": fact["id"],
                "s": fact["s"],
                "r": fact["r"],
                "o": fact_current_values[fact["id"]],
                "original_value": fact["o"],
                "cat": fact["cat"],
                "introduced_at": fact_introduced_at.get(fact["id"]),
                "update_history": fact_update_history.get(fact["id"], []),
            })

    result = {
        "persona": PERSONA,
        "n_sessions": len(sessions),
        "sessions": sessions,
        "fact_registry": all_facts_snapshot,
        "stats": {
            "total_facts_introduced": total_facts_introduced,
            "total_memory_tests": total_memory_tests,
            "total_updates": total_updates,
            "total_wildchat_convs": wc_idx,
            "total_tokens": sum(s["token_count"] for s in sessions),
        },
    }

    print(f"\nBuilt {len(sessions)} sessions:")
    print(f"  {total_facts_introduced} facts introduced")
    print(f"  {total_memory_tests} memory tests")
    print(f"  {total_updates} temporal updates")
    print(f"  {wc_idx} WildChat conversations used")
    print(f"  {result['stats']['total_tokens']:,} total tokens")

    return result


# --- Modal Preprocessing Wrapper ---

@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600 * 2,
    volumes={"/cache": model_volume, "/data": data_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def preprocess_wildchat_sessions(n_sessions: int = 100):
    """Mine WildChat into structured sessions on Modal."""
    os.environ["HF_HOME"] = "/cache"

    local_path = "/data/wildchat/wildchat_interactions_v2.jsonl"
    wildchat_convs = None

    if os.path.exists(local_path):
        print(f"Loading preprocessed WildChat from {local_path}...")
        wildchat_convs = []
        with open(local_path) as f:
            for line in f:
                entry = json.loads(line)
                messages = []
                for m in entry.get("prompt", []):
                    role_map = {"human": "user", "gpt": "assistant"}
                    role = role_map.get(m.get("from", ""), m.get("from", ""))
                    content = m.get("value", "").strip()
                    if content and role in ("user", "assistant"):
                        messages.append({"role": role, "content": content})
                if len(messages) >= 2:
                    wildchat_convs.append({
                        "type": "wildchat",
                        "messages": messages,
                        "id": entry.get("id", ""),
                    })
        print(f"  Loaded {len(wildchat_convs)} conversations")

    result = build_sessions(
        n_sessions=n_sessions,
        wildchat_convs=wildchat_convs,
        seed=42,
    )

    os.makedirs("/outputs/continual_facts", exist_ok=True)
    out_path = "/outputs/continual_facts/wildchat_sessions.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    output_volume.commit()

    print(f"Saved to {out_path}")
    return result["stats"]


# ===================================================================
# Phase 2: O-LoRA Continual Training
# ===================================================================

def _build_session_training_texts(session: dict, n_reps: int = 5) -> list[str]:
    """Build training texts from session facts + conversations + snippets.

    Combines repeated structured fact phrasings (main signal), identity
    and update exchange conversations (contextual reinforcement), and
    raw WildChat snippets (organic context).  Memory test conversations
    are deliberately excluded — they are eval-only.
    """
    texts = []

    for _ in range(n_reps):
        for fact in session["facts"]:
            texts.extend(generate_training_phrasings(fact))

    for snippet in session.get("raw_snippets", []):
        texts.append(snippet)

    for conv in session.get("conversations", []):
        if conv.get("type") in ("identity", "update"):
            full_text = "\n".join(
                f"{m['role'].title()}: {m['content']}"
                for m in conv["messages"]
            )
            texts.append(full_text)

    return texts


def _collect_eval_prompts(sessions: list[dict]) -> list[dict]:
    """Collect all eval prompts across sessions."""
    prompts = []
    for session in sessions:
        prompts.extend(session.get("eval_prompts", []))
    return prompts


def _build_completion_eval_prompts(sessions: list[dict]) -> list[dict]:
    """Build completion-style eval prompts from all introduced facts."""
    prompts = []
    seen = set()
    for session in sessions:
        for fact in session["facts"]:
            fid = fact.get("id", "")
            if fid in seen or fact.get("is_memory_test"):
                continue
            seen.add(fid)
            prompts.append({
                "prompt": f"{fact['s']} {fact['r']}",
                "gold": fact["o"],
                "eval_type": "completion",
                "session_id": session["session_id"],
            })
    return prompts


def _evaluate_fact_recall(
    model, tokenizer, prompts, device, max_new_tokens=50, batch_size=8,
):
    import torch
    model.eval()
    results_by_session: dict[int, list[dict]] = {}

    for batch_start in range(0, len(prompts), batch_size):
        batch = prompts[batch_start:batch_start + batch_size]
        texts = [p["prompt"] for p in batch]
        inputs = tokenizer(
            texts, return_tensors="pt", padding=True,
            truncation=True, max_length=256,
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=False, pad_token_id=tokenizer.pad_token_id,
            )

        for j, p in enumerate(batch):
            input_len = inputs["input_ids"][j].shape[0]
            generated = tokenizer.decode(
                outputs[j][input_len:], skip_special_tokens=True,
            ).strip()
            gold = p["gold"].lower().strip()
            gen_lower = generated.lower()

            gold_tokens = [
                t.strip(".,;:!?()")
                for t in gold.split()
                if len(t.strip(".,;:!?()")) > 2
            ]
            if gold_tokens:
                token_recall = (
                    sum(1 for t in gold_tokens if t in gen_lower)
                    / len(gold_tokens)
                )
            else:
                token_recall = 1.0 if gold in gen_lower else 0.0

            sid = p["session_id"]
            results_by_session.setdefault(sid, []).append({
                "exact": gold in gen_lower,
                "token_recall": token_recall,
            })

    return results_by_session


def _summarize_results(results_by_session: dict) -> dict:
    summary = {}
    all_items = []
    for sid, items in sorted(results_by_session.items()):
        acc = sum(r["exact"] for r in items) / max(len(items), 1)
        summary[f"s{sid}_acc"] = acc
        all_items.extend(items)
    summary["overall_acc"] = (
        sum(r["exact"] for r in all_items) / max(len(all_items), 1)
    )
    summary["overall_recall"] = (
        sum(r["token_recall"] for r in all_items) / max(len(all_items), 1)
    )
    summary["n_facts_eval"] = len(all_items)
    return summary


def _evaluate_reference_ppl(
    model, tokenizer, n_texts=30, max_seq_len=256, device="cuda",
):
    import numpy as np
    import torch
    from datasets import load_dataset

    ds = load_dataset(
        "wikitext", "wikitext-103-raw-v1", split="test", streaming=True,
    )
    texts = []
    for ex in ds:
        t = ex["text"].strip()
        if len(t) > 100:
            texts.append(t)
            if len(texts) >= n_texts:
                break

    model.eval()
    total_loss, total_tokens = 0.0, 0
    for i in range(0, len(texts), 8):
        batch_texts = texts[i:i + 8]
        inputs = tokenizer(
            batch_texts, return_tensors="pt", padding=True,
            truncation=True, max_length=max_seq_len,
        ).to(device)
        lab = inputs["input_ids"].clone()
        lab[inputs["attention_mask"] == 0] = -100
        with torch.no_grad():
            out = model(**inputs, labels=lab)
            nt = (lab[:, 1:] != -100).sum().item()
            total_loss += out.loss.item() * nt
            total_tokens += nt
    return float(np.exp(total_loss / max(total_tokens, 1)))


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600 * 12,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_olora(
    n_sessions: int = 100,
    lora_rank: int = 32,
    lora_alpha: int = 64,
    lr: float = 3e-4,
    epochs_per_session: int = 3,
    n_reps: int = 5,
    batch_size: int = 4,
    max_seq_len: int = 256,
    ortho_lambda: float = 1.0,
    eval_every: int = 10,
) -> dict:
    """Run O-LoRA through N sessions from preprocessed WildChat data."""
    import gc
    import time

    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader, TensorDataset

    os.environ["HF_HOME"] = "/cache"
    device = "cuda"

    sessions_path = "/outputs/continual_facts/wildchat_sessions.json"
    if not os.path.exists(sessions_path):
        print("ERROR: Run with --preprocess first to create sessions")
        return {}

    with open(sessions_path) as f:
        data = json.load(f)

    sessions = data["sessions"][:n_sessions]
    total_facts = sum(len(s["facts"]) for s in sessions)
    total_tokens = sum(s.get("token_count", 0) for s in sessions)

    print(f"\n{'#' * 70}")
    print("# O-LoRA CONTINUAL FACT LEARNING (WildChat + Persona)")
    print(f"# {len(sessions)} sessions, {total_facts} facts, {total_tokens:,} tokens")
    print(f"# rank={lora_rank}, lr={lr}, {epochs_per_session} epochs/session")
    print(f"# Eval every {eval_every} sessions on ALL accumulated prompts")
    print(f"{'#' * 70}")

    # Load model
    t0 = time.time()
    try:
        from unsloth import FastModel
        print(f"Loading {UNSLOTH_MODEL_ID} via Unsloth...")
        model, tokenizer = FastModel.from_pretrained(
            model_name=UNSLOTH_MODEL_ID,
            max_seq_length=max_seq_len,
            load_in_4bit=False, load_in_16bit=True, full_finetuning=False,
        )
        use_unsloth = True
        print(f"  Loaded via Unsloth in {time.time() - t0:.1f}s")
    except Exception as e:
        print(f"  Unsloth unavailable ({e}), falling back to HF...")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, device_map=device,
        )
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        use_unsloth = False
        print(f"  Loaded via HF in {time.time() - t0:.1f}s")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]

    prev_lora_A: dict[str, list[torch.Tensor]] = {}
    stage_results = []
    cumulative_eval_prompts: list[dict] = []
    cumulative_fact_count = 0

    for si, session in enumerate(sessions):
        t_session = time.time()
        facts = session["facts"]
        cumulative_fact_count += len(facts)

        # Collect eval prompts from this session
        for ep in session.get("eval_prompts", []):
            cumulative_eval_prompts.append(ep)

        if not facts:
            print(f"  Session {si + 1}: no facts, skipping")
            stage_results.append({
                "session_id": si + 1, "n_facts": 0,
                "n_cumulative": cumulative_fact_count, "skipped": True,
            })
            continue

        print(
            f"\n  Session {si + 1}/{len(sessions)}: {len(facts)} facts "
            f"({cumulative_fact_count} total, {session.get('token_count', 0):,} tokens)"
        )

        train_texts = _build_session_training_texts(session, n_reps=n_reps)

        encodings = tokenizer(
            train_texts, padding="max_length", truncation=True,
            max_length=max_seq_len, return_tensors="pt",
        )
        labels = encodings["input_ids"].clone()
        labels[encodings["attention_mask"] == 0] = -100
        dataset = TensorDataset(
            encodings["input_ids"], encodings["attention_mask"], labels,
        )
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        if use_unsloth:
            model = FastModel.get_peft_model(
                model, r=lora_rank, lora_alpha=lora_alpha,
                target_modules=target_modules, lora_dropout=0,
                bias="none", use_gradient_checkpointing="unsloth",
                random_state=42, max_seq_length=max_seq_len,
            )
        else:
            model = get_peft_model(model, LoraConfig(
                r=lora_rank, lora_alpha=lora_alpha,
                target_modules=target_modules, lora_dropout=0.05,
                bias="none", task_type="CAUSAL_LM",
            ))
            model.gradient_checkpointing_enable()

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr, weight_decay=0.01,
        )
        from torch.optim.lr_scheduler import CosineAnnealingLR
        total_steps = len(dataloader) * epochs_per_session
        scheduler = CosineAnnealingLR(
            optimizer, T_max=max(total_steps, 1), eta_min=0,
        )

        model.train()
        final_loss = 0.0
        for epoch in range(epochs_per_session):
            epoch_loss, n_batches = 0.0, 0
            for input_ids, attention_mask, batch_labels in dataloader:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                batch_labels = batch_labels.to(device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=batch_labels,
                )
                loss = outputs.loss

                if prev_lora_A:
                    ortho_loss = torch.tensor(0.0, device=device)
                    for name, param in model.named_parameters():
                        if "lora_A" in name and param.requires_grad:
                            key = name.replace(
                                ".lora_A.default.weight", ""
                            ).replace(".lora_A.weight", "")
                            if key in prev_lora_A:
                                for prev_A in prev_lora_A[key]:
                                    ortho_loss = ortho_loss + torch.abs(
                                        param @ prev_A.to(device).T
                                    ).sum()
                    loss = loss + ortho_lambda * ortho_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                epoch_loss += outputs.loss.item()
                n_batches += 1
            final_loss = epoch_loss / max(n_batches, 1)

        print(f"    loss={final_loss:.4f} ({time.time() - t_session:.0f}s)")

        model.eval()
        for name, param in model.named_parameters():
            if "lora_A" in name and param.requires_grad:
                key = name.replace(
                    ".lora_A.default.weight", ""
                ).replace(".lora_A.weight", "")
                if key not in prev_lora_A:
                    prev_lora_A[key] = []
                prev_lora_A[key].append(param.data.detach().cpu().clone())

        do_eval = (
            (si == 0)
            or ((si + 1) % eval_every == 0)
            or (si == len(sessions) - 1)
        )
        eval_summary = None

        if do_eval and cumulative_eval_prompts:
            t_eval = time.time()
            recall_prompts = [
                p for p in cumulative_eval_prompts
                if p.get("gold") is not None
            ]
            results = _evaluate_fact_recall(
                model, tokenizer, recall_prompts, device,
            ) if recall_prompts else {}
            eval_summary = _summarize_results(results)
            ref_ppl = _evaluate_reference_ppl(model, tokenizer, device=device)
            eval_summary["ref_ppl"] = ref_ppl
            print(
                f"    EVAL ({time.time() - t_eval:.0f}s): "
                f"overall={eval_summary['overall_acc']:.1%} "
                f"({eval_summary['n_facts_eval']} prompts), "
                f"ref_ppl={ref_ppl:.1f}"
            )

        stage_results.append({
            "session_id": si + 1,
            "n_facts": len(facts),
            "n_cumulative": cumulative_fact_count,
            "train_loss": final_loss,
            "eval": eval_summary,
            "elapsed_s": time.time() - t_session,
        })

        model = model.merge_and_unload()
        gc.collect()
        torch.cuda.empty_cache()

        if do_eval:
            os.makedirs("/outputs/continual_facts", exist_ok=True)
            with open("/outputs/continual_facts/olora_progress.json", "w") as f:
                json.dump({
                    "method": "olora", "model": MODEL_ID,
                    "stage_results": stage_results,
                    "n_lora_A": sum(len(v) for v in prev_lora_A.values()),
                }, f, indent=2)
            output_volume.commit()

    result = {
        "method": "olora", "model": MODEL_ID,
        "config": {
            "lora_rank": lora_rank, "lora_alpha": lora_alpha,
            "lr": lr, "epochs_per_session": epochs_per_session,
            "n_reps": n_reps, "ortho_lambda": ortho_lambda,
            "n_sessions": len(sessions),
        },
        "source": "wildchat+persona",
        "total_raw_tokens": total_tokens,
        "total_facts": cumulative_fact_count,
        "stage_results": stage_results,
        "n_lora_A": sum(len(v) for v in prev_lora_A.values()),
    }
    os.makedirs("/outputs/continual_facts", exist_ok=True)
    with open("/outputs/continual_facts/olora_wildchat_final.json", "w") as f:
        json.dump(result, f, indent=2)
    output_volume.commit()
    model_volume.commit()
    return result


# ===================================================================
# EWC+LoRA: Persistent adapter with Fisher penalty (proven approach)
# ===================================================================

def _compute_fisher_lora(model, dataloader, device, n_batches=100):
    """Compute Fisher information over LoRA adapter params only."""
    import torch

    new_fisher: dict[str, torch.Tensor] = {}
    model.eval()
    for name, param in model.named_parameters():
        if param.requires_grad:
            new_fisher[name] = torch.zeros(
                param.shape, device=device, dtype=torch.float32,
            )

    count = 0
    for batch in dataloader:
        if count >= n_batches:
            break
        input_ids = batch[0].to(device)
        attention_mask = batch[1].to(device)
        labels = batch[2].to(device)
        model.zero_grad()
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        outputs.loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                new_fisher[name] += param.grad.data.float().pow(2)
        count += 1

    for name in new_fisher:
        new_fisher[name] /= max(count, 1)
    return new_fisher, count


def _compute_ewc_loss(model, fisher, prev_params, device, ewc_lambda):
    """EWC penalty: λ × Σ F_i × (θ_i − θ*_i)²."""
    import torch

    loss = torch.tensor(0.0, device=device)
    if not fisher:
        return loss
    for name, param in model.named_parameters():
        if name in fisher and param.requires_grad:
            f = fisher[name].to(device, dtype=torch.float32)
            p = prev_params[name].to(device, dtype=torch.float32)
            loss = loss + (f * (param.float() - p).pow(2)).sum()
            del f, p
    return loss * ewc_lambda


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600 * 12,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_ewc_lora(
    n_sessions: int = 100,
    lora_rank: int = 32,
    lora_alpha: int = 64,
    lr: float = 2e-4,
    epochs_per_session: int = 3,
    n_reps: int = 5,
    batch_size: int = 4,
    max_seq_len: int = 256,
    ewc_lambda: float = 1e5,
    fisher_n_batches: int = 100,
    eval_every: int = 10,
) -> dict:
    """EWC+LoRA: persistent adapter with accumulated Fisher penalty.

    Unlike O-LoRA (merge-and-reinitialize), this keeps a single LoRA adapter
    across all sessions. EWC prevents the adapter from forgetting previously
    learned facts by penalizing changes to important parameters.

    This is the approach that achieved "zero forgetting + 98% learning" in
    the neuroplasticity experiments (EWC λ=1e7, LoRA lr=5e-5).
    """
    import gc
    import time

    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader, TensorDataset

    os.environ["HF_HOME"] = "/cache"
    device = "cuda"

    sessions_path = "/outputs/continual_facts/wildchat_sessions.json"
    output_volume.reload()
    if not os.path.exists(sessions_path):
        print("ERROR: Run --mem0 or --preprocess first to create sessions")
        return {}

    with open(sessions_path) as f:
        data = json.load(f)

    sessions = data["sessions"][:n_sessions]
    total_facts = sum(len(s["facts"]) for s in sessions)
    total_tokens = sum(s.get("token_count", 0) for s in sessions)

    print(f"\n{'#' * 70}")
    print("# EWC+LoRA CONTINUAL FACT LEARNING")
    print(f"# {len(sessions)} sessions, {total_facts} facts, {total_tokens:,} tokens")
    print(f"# rank={lora_rank}, lr={lr}, ewc_λ={ewc_lambda:.0e}")
    print(f"# {epochs_per_session} epochs/session, Fisher over {fisher_n_batches} batches")
    print(f"# Single persistent adapter — NO merge between sessions")
    print(f"{'#' * 70}")

    # ── Load model ──
    t0 = time.time()
    try:
        from unsloth import FastModel
        print(f"Loading {UNSLOTH_MODEL_ID} via Unsloth...")
        model, tokenizer = FastModel.from_pretrained(
            model_name=UNSLOTH_MODEL_ID,
            max_seq_length=max_seq_len,
            load_in_4bit=False, load_in_16bit=True, full_finetuning=False,
        )
        use_unsloth = True
        print(f"  Loaded via Unsloth in {time.time() - t0:.1f}s")
    except Exception as e:
        print(f"  Unsloth unavailable ({e}), falling back to HF...")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, device_map=device,
        )
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        use_unsloth = False
        print(f"  Loaded via HF in {time.time() - t0:.1f}s")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]

    # ── Create ONE persistent LoRA adapter ──
    if use_unsloth:
        model = FastModel.get_peft_model(
            model, r=lora_rank, lora_alpha=lora_alpha,
            target_modules=target_modules, lora_dropout=0,
            bias="none", use_gradient_checkpointing="unsloth",
            random_state=42, max_seq_length=max_seq_len,
        )
    else:
        model = get_peft_model(model, LoraConfig(
            r=lora_rank, lora_alpha=lora_alpha,
            target_modules=target_modules, lora_dropout=0.05,
            bias="none", task_type="CAUSAL_LM",
        ))
        model.gradient_checkpointing_enable()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  LoRA: {trainable:,} trainable / {total_params:,} total")

    # ── EWC state (persists across sessions) ──
    fisher: dict[str, torch.Tensor] = {}
    prev_params: dict[str, torch.Tensor] = {}
    n_fisher_stages = 0

    stage_results = []
    cumulative_eval_prompts: list[dict] = []
    cumulative_fact_count = 0

    for si, session in enumerate(sessions):
        t_session = time.time()
        facts = session["facts"]
        cumulative_fact_count += len(facts)

        for ep in session.get("eval_prompts", []):
            cumulative_eval_prompts.append(ep)

        if not facts:
            stage_results.append({
                "session_id": si + 1, "n_facts": 0,
                "n_cumulative": cumulative_fact_count, "skipped": True,
            })
            continue

        print(
            f"\n  Session {si + 1}/{len(sessions)}: {len(facts)} facts "
            f"({cumulative_fact_count} total)"
        )

        # ── Build training data ──
        train_texts = _build_session_training_texts(session, n_reps=n_reps)
        encodings = tokenizer(
            train_texts, padding="max_length", truncation=True,
            max_length=max_seq_len, return_tensors="pt",
        )
        labels = encodings["input_ids"].clone()
        labels[encodings["attention_mask"] == 0] = -100
        dataset = TensorDataset(
            encodings["input_ids"], encodings["attention_mask"], labels,
        )
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # ── Rebuild optimizer per session (reset Adam state) ──
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr, weight_decay=0.01,
        )
        from torch.optim.lr_scheduler import CosineAnnealingLR
        total_steps = len(dataloader) * epochs_per_session
        scheduler = CosineAnnealingLR(
            optimizer, T_max=max(total_steps, 1), eta_min=0,
        )

        # ── Train with EWC penalty ──
        model.train()
        final_loss = 0.0
        final_ewc = 0.0
        for epoch in range(epochs_per_session):
            epoch_loss, epoch_ewc, n_batches = 0.0, 0.0, 0
            for input_ids, attention_mask, batch_labels in dataloader:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                batch_labels = batch_labels.to(device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=batch_labels,
                )
                loss = outputs.loss

                # EWC penalty
                ewc_loss = _compute_ewc_loss(
                    model, fisher, prev_params, device, ewc_lambda,
                )
                total_loss = loss + ewc_loss

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                epoch_loss += loss.item()
                epoch_ewc += ewc_loss.item()
                n_batches += 1

            final_loss = epoch_loss / max(n_batches, 1)
            final_ewc = epoch_ewc / max(n_batches, 1)

        print(
            f"    loss={final_loss:.4f}, ewc={final_ewc:.4f} "
            f"({time.time() - t_session:.0f}s)"
        )

        # ── Compute Fisher over this session's data ──
        t_fisher = time.time()
        new_fisher, n_fisher_batches = _compute_fisher_lora(
            model, dataloader, device, n_batches=fisher_n_batches,
        )

        for name, param in model.named_parameters():
            if name in new_fisher:
                if name in fisher:
                    fisher[name] = (
                        fisher[name].to(device, dtype=torch.float32)
                        + new_fisher[name]
                    ).to(torch.bfloat16).cpu()
                else:
                    fisher[name] = new_fisher[name].to(torch.bfloat16).cpu()
                prev_params[name] = param.data.to(torch.bfloat16).cpu()

        n_fisher_stages += 1
        fisher_sum = sum(v.float().sum().item() for v in fisher.values())
        print(
            f"    Fisher: {n_fisher_stages} stages accumulated "
            f"(sum={fisher_sum:.2e}, {time.time() - t_fisher:.0f}s)"
        )

        del new_fisher
        gc.collect()
        torch.cuda.empty_cache()

        # ── Evaluate at checkpoints ──
        do_eval = (
            (si == 0)
            or ((si + 1) % eval_every == 0)
            or (si == len(sessions) - 1)
        )
        eval_summary = None

        if do_eval and cumulative_eval_prompts:
            t_eval = time.time()
            recall_prompts = [
                p for p in cumulative_eval_prompts
                if p.get("gold") is not None
            ]
            results = _evaluate_fact_recall(
                model, tokenizer, recall_prompts, device,
            ) if recall_prompts else {}
            eval_summary = _summarize_results(results)
            ref_ppl = _evaluate_reference_ppl(model, tokenizer, device=device)
            eval_summary["ref_ppl"] = ref_ppl
            print(
                f"    EVAL ({time.time() - t_eval:.0f}s): "
                f"overall={eval_summary['overall_acc']:.1%} "
                f"({eval_summary['n_facts_eval']} prompts), "
                f"ref_ppl={ref_ppl:.1f}"
            )

        stage_results.append({
            "session_id": si + 1,
            "n_facts": len(facts),
            "n_cumulative": cumulative_fact_count,
            "train_loss": final_loss,
            "ewc_loss": final_ewc,
            "eval": eval_summary,
            "elapsed_s": time.time() - t_session,
        })

        if do_eval:
            os.makedirs("/outputs/continual_facts", exist_ok=True)
            with open("/outputs/continual_facts/ewc_lora_progress.json", "w") as f:
                json.dump({
                    "method": "ewc_lora", "model": MODEL_ID,
                    "stage_results": stage_results,
                    "n_fisher_stages": n_fisher_stages,
                }, f, indent=2)
            output_volume.commit()

    result = {
        "method": "ewc_lora", "model": MODEL_ID,
        "config": {
            "lora_rank": lora_rank, "lora_alpha": lora_alpha,
            "lr": lr, "epochs_per_session": epochs_per_session,
            "n_reps": n_reps, "ewc_lambda": ewc_lambda,
            "fisher_n_batches": fisher_n_batches,
            "n_sessions": len(sessions),
        },
        "source": "wildchat+persona",
        "total_raw_tokens": total_tokens,
        "total_facts": cumulative_fact_count,
        "stage_results": stage_results,
        "n_fisher_stages": n_fisher_stages,
    }
    os.makedirs("/outputs/continual_facts", exist_ok=True)
    with open("/outputs/continual_facts/ewc_lora_final.json", "w") as f:
        json.dump(result, f, indent=2)
    output_volume.commit()
    model_volume.commit()
    return result


# ===================================================================
# Mem0 Baseline (Retrieval-Based Memory Control)
# ===================================================================

def _save_mem0_progress(stage_results, stats, llm_model, vol):
    os.makedirs("/outputs/continual_facts", exist_ok=True)

    def _compact_sr(sr):
        out = dict(sr)
        ev = out.get("eval")
        if isinstance(ev, dict):
            out["eval"] = {
                k: v for k, v in ev.items()
                if k not in ("recall_results", "applied_results")
            }
        return out

    with open("/outputs/continual_facts/mem0_progress.json", "w") as f:
        json.dump({
            "method": "mem0", "llm_model": llm_model,
            "stage_results": [_compact_sr(sr) for sr in stage_results],
            "stats": stats,
        }, f, indent=2)
    vol.commit()


@app.function(
    image=mem0_image,
    timeout=3600 * 6,
    volumes={"/outputs": output_volume},
    secrets=[modal.Secret.from_name("openai-secret", required_keys=["OPENAI_API_KEY"])],
)
def run_mem0_baseline(
    n_sessions: int = 100,
    eval_every: int = 10,
    llm_model: str = "gpt-5.4",
) -> dict:
    """Run Mem0 retrieval-based memory as a control baseline.

    Processes the same sessions as O-LoRA but uses Mem0's
    extract+store+retrieve pipeline with OpenAI for generation.
    Every memory add, search, and evaluation is logged to an
    auditable trace file.
    """
    import time

    import openai

    print(f"\n{'#' * 70}")
    print("# MEM0 BASELINE — RETRIEVAL-BASED MEMORY CONTROL")
    print(f"# LLM: {llm_model}")
    print(f"# Eval every {eval_every} sessions")
    print(f"{'#' * 70}")

    # ── Load or generate sessions ──
    sessions_path = "/outputs/continual_facts/wildchat_sessions.json"
    output_volume.reload()

    if os.path.exists(sessions_path):
        print(f"\nLoading preprocessed sessions from {sessions_path}...")
        with open(sessions_path) as f:
            data = json.load(f)
        sessions = data["sessions"][:n_sessions]
        print(
            f"  Loaded {len(sessions)} sessions, "
            f"{sum(len(s.get('facts', [])) for s in sessions)} total facts"
        )
    else:
        print("\nNo preprocessed sessions found, generating with placeholders...")
        rng = random.Random(42)
        convs = _make_placeholder_conversations(n_sessions * 20, rng)
        data = build_sessions(
            n_sessions=n_sessions,
            wildchat_convs=convs,
            seed=42,
        )
        sessions = data["sessions"][:n_sessions]
        os.makedirs("/outputs/continual_facts", exist_ok=True)
        with open(sessions_path, "w") as f:
            json.dump(data, f, indent=2)
        output_volume.commit()
        print(f"  Generated and saved {len(sessions)} sessions")

    total_facts = sum(len(s.get("facts", [])) for s in sessions)
    print(f"\n  {len(sessions)} sessions, {total_facts} facts total")

    # ── Initialize memory store ──
    # Transparent implementation: extract facts via LLM, embed via OpenAI,
    # store in-memory, cosine similarity search. Same pipeline as Mem0
    # but fully auditable and no black-box persistence bugs.
    import numpy as np

    client = openai.OpenAI()

    class MemoryStore:
        """Minimal fact-extraction + embedding store matching Mem0's pipeline."""

        def __init__(self, oai_client, extract_model, embed_model="text-embedding-3-small"):
            self.client = oai_client
            self.extract_model = extract_model
            self.embed_model = embed_model
            self.memories: list[dict] = []

        def add(self, text: str) -> dict:
            resp = self.client.chat.completions.create(
                model=self.extract_model,
                messages=[
                    {"role": "system", "content": (
                        "Extract ONLY the facts explicitly stated in the user's "
                        "message. Return each fact as a single concise sentence "
                        "on its own line. Do NOT infer, guess, or include "
                        "'not provided' / 'not specified' entries. Only output "
                        "facts that are clearly stated. Focus on: personal info, "
                        "role, company, location, tools, tech stack, preferences, "
                        "team members, projects, and workflows."
                    )},
                    {"role": "user", "content": text},
                ],
                max_completion_tokens=300, temperature=0.1,
            )
            raw = (resp.choices[0].message.content or "").strip()
            facts = [
                f.strip().lstrip("-•· 0123456789.")
                for f in raw.split("\n") if f.strip()
            ]
            skip_phrases = {"not provided", "not specified", "not applicable", "n/a", "unknown"}
            stored = []
            for fact in facts:
                if len(fact) < 10:
                    continue
                if any(sp in fact.lower() for sp in skip_phrases):
                    continue
                emb_resp = self.client.embeddings.create(
                    model=self.embed_model, input=fact,
                )
                self.memories.append({
                    "text": fact,
                    "embedding": emb_resp.data[0].embedding,
                    "source": text[:200],
                })
                stored.append({"memory": fact, "event": "ADD"})
            return {"results": stored}

        def search(self, query: str, limit: int = 10) -> list[dict]:
            if not self.memories:
                return []
            emb_resp = self.client.embeddings.create(
                model=self.embed_model, input=query,
            )
            q_vec = np.array(emb_resp.data[0].embedding)
            scored = []
            for mem in self.memories:
                m_vec = np.array(mem["embedding"])
                score = float(np.dot(q_vec, m_vec) / (
                    np.linalg.norm(q_vec) * np.linalg.norm(m_vec) + 1e-9
                ))
                scored.append((score, mem))
            scored.sort(key=lambda x: x[0], reverse=True)
            return [
                {"memory": m["text"], "score": round(s, 4)}
                for s, m in scored[:limit]
            ]

        def get_all(self) -> list[dict]:
            return [{"memory": m["text"]} for m in self.memories]

    memory_store = MemoryStore(client, extract_model=llm_model)
    print(f"  Memory store: transparent extract+embed+retrieve (model={llm_model})")

    # ── Tracking state ──
    traces: list[dict] = []
    stage_results: list[dict] = []
    cumulative_eval_prompts: list[dict] = []
    cumulative_fact_count = 0
    stats = {
        "add_calls": 0, "search_calls": 0, "gen_calls": 0,
        "add_errors": 0, "search_errors": 0, "gen_errors": 0,
        "total_input_tokens": 0, "total_output_tokens": 0,
    }

    t_start = time.time()

    for si, session in enumerate(sessions):
        t_session = time.time()
        sid = session["session_id"]
        facts = session.get("facts", [])
        cumulative_fact_count += len(facts)

        for ep in session.get("eval_prompts", []):
            cumulative_eval_prompts.append(ep)

        # ── Feed identity/update conversations to Mem0 ──
        n_added = 0
        session_memories_extracted: list[str] = []

        for conv in session.get("conversations", []):
            conv_type = conv.get("type", "")
            if conv_type not in ("identity", "update"):
                continue

            for msg in conv.get("messages", []):
                if msg.get("role") != "user":
                    continue
                content = msg["content"]
                try:
                    result = memory_store.add(content)
                    extracted = result.get("results", [])

                    mem_texts = [
                        item.get("memory", str(item)) if isinstance(item, dict) else str(item)
                        for item in (extracted or [])
                    ]
                    raw_keys = list(result.keys()) if isinstance(result, dict) else type(result).__name__
                    # Log full raw result for first add to diagnose persistence
                    raw_dump = None
                    if stats["add_calls"] == 0:
                        try:
                            raw_dump = json.loads(json.dumps(result, default=str))
                        except Exception:
                            raw_dump = str(result)[:500]
                    traces.append({
                        "action": "add",
                        "session_id": sid,
                        "input": content,
                        "extracted_memories": mem_texts,
                        "raw_keys": raw_keys,
                        **({"raw_result": raw_dump} if raw_dump else {}),
                    })
                    session_memories_extracted.extend(mem_texts)
                    n_added += 1
                    stats["add_calls"] += 1
                except Exception as e:
                    if stats["add_errors"] == 0:
                        print(f"    [ADD ERROR] {type(e).__name__}: {e}")
                    traces.append({
                        "action": "add_error",
                        "session_id": sid,
                        "input": content,
                        "error": str(e),
                    })
                    stats["add_errors"] += 1

        elapsed = time.time() - t_session
        if n_added > 0 or facts:
            print(
                f"\n  Session {sid:>3}/{len(sessions)}: "
                f"{len(facts)} facts, {n_added} Mem0 adds "
                f"({len(session_memories_extracted)} memories extracted) "
                f"[{elapsed:.1f}s]"
            )
            for mem_text in session_memories_extracted[:3]:
                print(f"    + {mem_text[:120]}")

        # Diagnostic: verify persistence after first session
        if si == 0 and n_added > 0:
            diag_all = memory_store.get_all()
            diag_search = memory_store.search("Alex Chen", limit=3)
            print(f"\n  [DIAG] Stored: {len(diag_all)} memories, search('Alex Chen'): {len(diag_search)} results")
            if diag_search:
                print(f"  [DIAG] Top result: {diag_search[0]['memory'][:100]} (score={diag_search[0].get('score', '?')})")

        # ── Evaluate at checkpoints ──
        do_eval = (
            (si == 0)
            or ((si + 1) % eval_every == 0)
            or (si == len(sessions) - 1)
        )

        eval_summary = None
        if do_eval and cumulative_eval_prompts:
            t_eval = time.time()
            recall_results: list[dict] = []
            applied_results: list[dict] = []

            for ep in cumulative_eval_prompts:
                prompt = ep["prompt"]
                eval_type = ep.get("eval_type", "recall")

                # Search Mem0 for relevant memories
                memories_text: list[str] = []
                try:
                    search_results = memory_store.search(prompt, limit=10)
                    for sr in search_results:
                        mem_content = sr.get("memory", "")
                        if mem_content:
                            memories_text.append(mem_content)
                    stats["search_calls"] += 1
                except Exception as e:
                    traces.append({
                        "action": "search_error",
                        "session_id": sid,
                        "prompt": prompt,
                        "error": str(e),
                    })
                    stats["search_errors"] += 1

                # Build context-augmented prompt
                if memories_text:
                    memory_block = "\n".join(f"- {m}" for m in memories_text)
                    system_prompt = (
                        "You are a helpful AI assistant. You have the following "
                        "memories about the user from past conversations:\n\n"
                        f"{memory_block}\n\n"
                        "Use this information to provide personalized, accurate "
                        "responses. Apply your knowledge proactively — don't just "
                        "recall facts, use them to inform your decisions."
                    )
                else:
                    system_prompt = "You are a helpful AI assistant."

                # Generate response via OpenAI
                generated = ""
                usage: dict = {}
                try:
                    resp = client.chat.completions.create(
                        model=llm_model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": prompt},
                        ],
                        max_completion_tokens=500,
                        temperature=0.1,
                    )
                    generated = (resp.choices[0].message.content or "").strip()
                    usage = {
                        "input_tokens": resp.usage.prompt_tokens,
                        "output_tokens": resp.usage.completion_tokens,
                    }
                    stats["gen_calls"] += 1
                    stats["total_input_tokens"] += usage.get("input_tokens", 0)
                    stats["total_output_tokens"] += usage.get("output_tokens", 0)
                except Exception as e:
                    traces.append({
                        "action": "gen_error",
                        "session_id": sid,
                        "prompt": prompt,
                        "error": str(e),
                    })
                    stats["gen_errors"] += 1

                gen_lower = generated.lower()

                if eval_type == "recall":
                    gold = (ep.get("gold") or "").lower().strip()
                    gold_tokens = [
                        t.strip(".,;:!?()")
                        for t in gold.split()
                        if len(t.strip(".,;:!?()")) > 2
                    ]
                    if gold_tokens:
                        token_recall = (
                            sum(1 for t in gold_tokens if t in gen_lower)
                            / len(gold_tokens)
                        )
                    else:
                        token_recall = 1.0 if gold in gen_lower else 0.0

                    exact = gold in gen_lower
                    entry = {
                        "eval_type": "recall",
                        "session_id": ep.get("session_id"),
                        "source_session": ep.get("source_session"),
                        "fact_id": ep.get("fact_id", ""),
                        "exact": exact,
                        "token_recall": token_recall,
                    }
                    recall_results.append(entry)

                    traces.append({
                        "action": "eval_recall",
                        "session_id": ep.get("session_id"),
                        "fact_id": ep.get("fact_id", ""),
                        "prompt": prompt,
                        "gold": ep.get("gold", ""),
                        "generated": generated[:500],
                        "memories_retrieved": memories_text[:5],
                        "exact": exact,
                        "token_recall": token_recall,
                        "usage": usage,
                    })

                elif eval_type == "applied":
                    keywords = ep.get("eval_keywords", [])
                    anti_keywords = ep.get("eval_anti_keywords", [])

                    kw_found = [kw for kw in keywords if kw.lower() in gen_lower]
                    kw_missing = [kw for kw in keywords if kw.lower() not in gen_lower]
                    anti_found = [kw for kw in anti_keywords if kw.lower() in gen_lower]

                    kw_score = len(kw_found) / max(len(keywords), 1)
                    score = kw_score if not anti_found else 0.0

                    entry = {
                        "eval_type": "applied",
                        "session_id": ep.get("session_id"),
                        "test_id": ep.get("test_id", ""),
                        "score": score,
                        "keywords_found": kw_found,
                        "keywords_missing": kw_missing,
                        "anti_keywords_found": anti_found,
                    }
                    applied_results.append(entry)

                    traces.append({
                        "action": "eval_applied",
                        "session_id": ep.get("session_id"),
                        "test_id": ep.get("test_id", ""),
                        "prompt": prompt,
                        "generated": generated[:800],
                        "memories_retrieved": memories_text[:5],
                        "expected": ep.get("expected_behavior", ""),
                        "keywords_found": kw_found,
                        "keywords_missing": kw_missing,
                        "anti_keywords_found": anti_found,
                        "score": score,
                        "usage": usage,
                    })

            # Compute summary
            n_recall = len(recall_results)
            n_applied = len(applied_results)
            recall_acc = sum(r["exact"] for r in recall_results) / max(n_recall, 1)
            recall_tok = sum(r["token_recall"] for r in recall_results) / max(n_recall, 1)
            applied_avg = sum(r["score"] for r in applied_results) / max(n_applied, 1)

            eval_summary = {
                "recall_exact_acc": recall_acc,
                "recall_token_recall": recall_tok,
                "n_recall": n_recall,
                "applied_avg_score": applied_avg,
                "n_applied": n_applied,
                "overall_acc": recall_acc,
                "overall_recall": recall_tok,
                "n_facts_eval": n_recall + n_applied,
                "recall_results": recall_results,
                "applied_results": applied_results,
            }

            print(
                f"    EVAL ({time.time() - t_eval:.0f}s): "
                f"recall={recall_acc:.1%} ({n_recall}), "
                f"applied={applied_avg:.1%} ({n_applied}), "
                f"token_recall={recall_tok:.1%}"
            )

        stage_results.append({
            "session_id": sid,
            "n_facts": len(facts),
            "n_cumulative": cumulative_fact_count,
            "n_mem0_adds": n_added,
            "eval": eval_summary,
            "elapsed_s": time.time() - t_session,
        })

        if do_eval:
            _save_mem0_progress(stage_results, stats, llm_model, output_volume)

    # ── Final report ──
    all_memories = memory_store.get_all()

    total_elapsed = time.time() - t_start

    def _strip_eval_details(sr: dict) -> dict:
        """Strip large per-prompt lists from eval dicts for compact JSON."""
        out = dict(sr)
        ev = out.get("eval")
        if isinstance(ev, dict):
            out["eval"] = {
                k: v for k, v in ev.items()
                if k not in ("recall_results", "applied_results")
            }
        return out

    result = {
        "method": "mem0",
        "llm_model": llm_model,
        "config": {"n_sessions": len(sessions), "eval_every": eval_every},
        "total_facts": cumulative_fact_count,
        "stats": stats,
        "stage_results": [_strip_eval_details(sr) for sr in stage_results],
        "all_memories_stored": [
            item.get("memory", str(item)) if isinstance(item, dict) else str(item)
            for item in all_memories
        ],
        "n_memories_stored": len(all_memories),
        "total_elapsed_s": total_elapsed,
    }

    os.makedirs("/outputs/continual_facts", exist_ok=True)
    with open("/outputs/continual_facts/mem0_final.json", "w") as f:
        json.dump(result, f, indent=2)
    with open("/outputs/continual_facts/mem0_traces.json", "w") as f:
        json.dump(traces, f, indent=2)
    output_volume.commit()

    print(f"\n{'=' * 70}")
    print("  MEM0 BASELINE COMPLETE")
    print(f"  Total time: {total_elapsed / 60:.1f} min")
    print(f"  Mem0 add calls: {stats['add_calls']} ({stats['add_errors']} errors)")
    print(f"  Search calls:   {stats['search_calls']} ({stats['search_errors']} errors)")
    print(f"  Gen calls:      {stats['gen_calls']} ({stats['gen_errors']} errors)")
    print(f"  Memories stored: {len(all_memories)}")
    print(f"  Input tokens:   {stats['total_input_tokens']:,}")
    print(f"  Output tokens:  {stats['total_output_tokens']:,}")
    print(f"  Traces: /outputs/continual_facts/mem0_traces.json")
    print(f"{'=' * 70}")

    return result


# ===================================================================
# Entrypoint
# ===================================================================

@app.local_entrypoint()
def main(
    preprocess: bool = False,
    mem0: bool = False,
    ewc_lora: bool = False,
    n_sessions: int = 100,
    epochs: int = 3,
    n_reps: int = 5,
    eval_every: int = 10,
):
    if preprocess:
        print("Phase 1: Mining WildChat into sessions with persona...")
        stats = preprocess_wildchat_sessions.remote(n_sessions=n_sessions)
        print(
            f"Done: {stats['total_facts_introduced']} facts, "
            f"{stats['total_memory_tests']} memory tests, "
            f"{stats['total_updates']} temporal updates"
        )
        return

    if ewc_lora:
        print(f"EWC+LoRA continual training through {n_sessions} sessions")
        result = run_ewc_lora.remote(
            n_sessions=n_sessions,
            epochs_per_session=epochs,
            n_reps=n_reps,
            eval_every=eval_every,
        )
        if not result:
            return

        print(f"\n{'=' * 80}")
        print(f"  EWC+LoRA RETENTION CURVE — {result['config']['n_sessions']} sessions")
        print(f"  λ={result['config']['ewc_lambda']:.0e}, lr={result['config']['lr']}")
        print(f"{'=' * 80}")
        print(f"  {'Session':<10} {'Facts':>8} {'Loss':>8} {'EWC':>8} {'Overall':>8} {'RefPPL':>8} {'Time':>6}")
        print(f"  {'-' * 62}")

        for sr in result["stage_results"]:
            if sr.get("skipped"):
                continue
            ev = sr.get("eval")
            ewc_str = f"{sr.get('ewc_loss', 0):>7.4f}"
            if ev:
                print(
                    f"  {sr['session_id']:<10} {sr['n_cumulative']:>8} "
                    f"{sr['train_loss']:>7.4f} {ewc_str} "
                    f"{ev['overall_acc']:>7.1%} "
                    f"{ev['ref_ppl']:>7.1f} {sr['elapsed_s']:>5.0f}s"
                )
            else:
                print(
                    f"  {sr['session_id']:<10} {sr['n_cumulative']:>8} "
                    f"{sr['train_loss']:>7.4f} {ewc_str} "
                    f"{'--':>8} {'--':>8} {sr['elapsed_s']:>5.0f}s"
                )

        print(f"\n  Fisher stages: {result['n_fisher_stages']}")
        print(f"{'=' * 80}")
        return

    if mem0:
        print(f"Running Mem0 baseline through {n_sessions} sessions...")
        result = run_mem0_baseline.remote(
            n_sessions=n_sessions,
            eval_every=eval_every,
        )
        if not result:
            print("ERROR: Mem0 baseline returned no results")
            return

        print(f"\n{'=' * 80}")
        print(f"  MEM0 BASELINE RESULTS — {result['config']['n_sessions']} sessions")
        print(f"  LLM: {result['llm_model']}")
        print(f"{'=' * 80}")
        print(f"  {'Session':<10} {'Facts':>8} {'Recall':>8} {'Applied':>8} {'TokRecall':>10} {'Time':>6}")
        print(f"  {'-' * 56}")

        for sr in result["stage_results"]:
            ev = sr.get("eval")
            if ev:
                print(
                    f"  {sr['session_id']:<10} {sr['n_cumulative']:>8} "
                    f"{ev.get('recall_exact_acc', ev.get('overall_acc', 0)):>7.1%} "
                    f"{ev.get('applied_avg_score', 0):>7.1%} "
                    f"{ev.get('recall_token_recall', ev.get('overall_recall', 0)):>9.1%} "
                    f"{sr['elapsed_s']:>5.0f}s"
                )

        st = result.get("stats", {})
        print(f"\n  Memories stored: {result.get('n_memories_stored', 0)}")
        print(
            f"  Tokens: {st.get('total_input_tokens', 0):,} in, "
            f"{st.get('total_output_tokens', 0):,} out"
        )
        print(f"  Time: {result.get('total_elapsed_s', 0) / 60:.1f} min")
        print(f"{'=' * 80}")
        return

    print(f"Phase 2: O-LoRA continual training through {n_sessions} sessions")
    result = run_olora.remote(
        n_sessions=n_sessions,
        epochs_per_session=epochs,
        n_reps=n_reps,
        eval_every=eval_every,
    )

    if not result:
        return

    print(f"\n{'=' * 80}")
    print(f"  O-LoRA RETENTION CURVE — {result['config']['n_sessions']} sessions")
    print(f"  Source: WildChat + Persona ({result['total_raw_tokens']:,} tokens)")
    print(f"{'=' * 80}")
    print(f"  {'Session':<10} {'Facts':>8} {'Loss':>8} {'Overall':>8} {'RefPPL':>8} {'Time':>6}")
    print(f"  {'-' * 54}")

    for sr in result["stage_results"]:
        if sr.get("skipped"):
            continue
        ev = sr.get("eval")
        if ev:
            print(
                f"  {sr['session_id']:<10} {sr['n_cumulative']:>8} "
                f"{sr['train_loss']:>7.4f} {ev['overall_acc']:>7.1%} "
                f"{ev['ref_ppl']:>7.1f} {sr['elapsed_s']:>5.0f}s"
            )
        else:
            print(
                f"  {sr['session_id']:<10} {sr['n_cumulative']:>8} "
                f"{sr['train_loss']:>7.4f} {'--':>8} {'--':>8} "
                f"{sr['elapsed_s']:>5.0f}s"
            )

    evals_with_s1 = [
        sr for sr in result["stage_results"]
        if sr.get("eval") and "s1_acc" in sr["eval"]
    ]
    if len(evals_with_s1) >= 2:
        first = evals_with_s1[0]["eval"]["s1_acc"]
        last = evals_with_s1[-1]["eval"]["s1_acc"]
        print(
            f"\n  Session 1 retention: {first:.0%} -> {last:.0%} "
            f"(forgot {first - last:+.0%})"
        )

    print(f"\n  LoRA A matrices stored: {result['n_lora_A']}")
    print(f"{'=' * 80}")


# ===================================================================
# Local Test — runs without Modal, prints session samples
# ===================================================================

def test_local(n_sessions: int = 10, use_wildchat: bool = False, seed: int = 42):
    """Build sample sessions locally and print detailed inspection output."""
    rng = random.Random(seed)

    if use_wildchat:
        try:
            print("Loading WildChat conversations (streaming)...")
            convs = load_wildchat_conversations(
                n_sessions * 15, seed=seed, streaming=True,
            )
            print(f"  Loaded {len(convs)} conversations")
        except Exception as e:
            print(f"Could not load WildChat ({e}), using placeholders")
            convs = _make_placeholder_conversations(n_sessions * 15, rng)
    else:
        print("Using placeholder conversations (pass --use-wildchat for real data)")
        convs = _make_placeholder_conversations(n_sessions * 15, rng)

    print(f"\nBuilding {n_sessions} sessions...\n")
    data = build_sessions(
        n_sessions=n_sessions,
        wildchat_convs=convs,
        convs_per_session_range=(5, 15),
        seed=seed,
    )

    sessions = data["sessions"]
    SEP = "=" * 70

    # Print detailed view of select sessions:
    # first few, first memory test, a temporal update if any, and the last
    detail_sessions = [0, 1, 2, 4]
    for i, s in enumerate(sessions):
        if s.get("facts_updated"):
            detail_sessions.append(i)
            if i + 1 < len(sessions):
                detail_sessions.append(i + 1)
            break
    detail_sessions.append(len(sessions) - 1)
    detail_sessions = sorted(set(i for i in detail_sessions if i < len(sessions)))

    for idx in detail_sessions:
        session = sessions[idx]
        si = session["session_id"]
        print(f"\n{SEP}")
        print(
            f"SESSION {si}  ({session['n_conversations']} conversations: "
            f"{session['n_wildchat']} WildChat + {session['n_injected']} injected "
            f"+ {session['n_memory_tests']} tests)"
        )
        print(SEP)

        for ci, conv in enumerate(session["conversations"][:8]):
            ctype = conv.get("type", "unknown").upper()
            label = f"[{ctype}]"
            if ctype == "IDENTITY":
                facts = conv.get("establishes", [])
                label += f" Establishes: {', '.join(facts)}"
            elif ctype == "UPDATE":
                label += (
                    f" {conv.get('old_value', '?')} -> {conv.get('new_value', '?')}"
                )
            elif ctype == "MEMORY_TEST":
                tests = conv.get("tests", [])
                src = conv.get("source_session", "?")
                label += f" Tests: {', '.join(tests)} (from session {src})"
                if conv.get("is_temporal"):
                    label += " [TEMPORAL]"
            print(f"\n  {label}")
            for m in conv["messages"]:
                role = m["role"].title()
                content = m["content"][:200]
                if len(m["content"]) > 200:
                    content += "..."
                print(f"    {role}: {content}")

        remaining = session["n_conversations"] - 8
        if remaining > 0:
            print(f"\n  ... ({remaining} more conversations)")

        if session["facts_introduced"]:
            print(f"\n  Facts Introduced:")
            for fact in session["facts"]:
                if not fact.get("is_update"):
                    print(f"    {fact['id']}: {fact['s']} {fact['r']} {fact['o']}")

        if session["facts_updated"]:
            print(f"\n  Temporal Updates:")
            for upd in session["facts_updated"]:
                print(f"    {upd['id']}: {upd['old']} -> {upd['new']}")

        if session["eval_prompts"]:
            print(f"\n  Memory Tests:")
            for ep in session["eval_prompts"]:
                temporal_tag = " [TEMPORAL]" if ep.get("is_temporal") else ""
                print(
                    f"    Q: {ep['prompt']}\n"
                    f"    A: {ep['gold']}\n"
                    f"    (fact: {ep['fact_id']}, from session {ep['source_session']})"
                    f"{temporal_tag}"
                )

        phrasings = _build_session_training_texts(session, n_reps=1)
        n_show = min(5, len(phrasings))
        if phrasings:
            print(f"\n  Training Phrasings (sample {n_show}/{len(phrasings)}):")
            for p in phrasings[:n_show]:
                text = p[:120]
                if len(p) > 120:
                    text += "..."
                print(f"    - {text}")

    # Summary
    print(f"\n\n{SEP}")
    print("FACT REGISTRY SNAPSHOT")
    print(SEP)
    for fact in data["fact_registry"]:
        changed = ""
        if fact["o"] != fact["original_value"]:
            changed = f"  (was: {fact['original_value']})"
        print(
            f"  {fact['id']:<25} {fact['s']} {fact['r']} {fact['o']}"
            f"  [session {fact['introduced_at']}]{changed}"
        )

    print(f"\n{SEP}")
    print("MEMORY TEST SUMMARY")
    print(SEP)
    tests_by_session: dict[int, list[dict]] = {}
    for session in sessions:
        for ep in session.get("eval_prompts", []):
            tests_by_session.setdefault(ep["session_id"], []).append(ep)
    for sid in sorted(tests_by_session):
        tests = tests_by_session[sid]
        parts = []
        for t in tests:
            label = t["fact_id"]
            if t.get("is_temporal"):
                label += " [T]"
            parts.append(label)
        temporal = sum(1 for t in tests if t.get("is_temporal"))
        temporal_tag = f" ({temporal} temporal)" if temporal else ""
        print(f"  Session {sid}: {len(tests)} tests{temporal_tag} — {', '.join(parts)}")

    all_temporal = [
        (fact, upd_s, upd_v)
        for fact in FACT_REGISTRY
        for upd_s, upd_v in fact.get("updates", [])
    ]
    if all_temporal:
        print(f"\n{SEP}")
        print("TEMPORAL UPDATES PLANNED (full schedule)")
        print(SEP)
        for fact, upd_session, upd_value in sorted(all_temporal, key=lambda x: x[1]):
            in_range = "  <-- in test" if upd_session <= n_sessions else ""
            print(
                f"  Session {upd_session:>3}: {fact['id']}: "
                f"{fact['o']} -> {upd_value}{in_range}"
            )

    stats = data["stats"]
    print(f"\n{SEP}")
    print("STATS")
    print(SEP)
    print(f"  Sessions:          {data['n_sessions']}")
    print(f"  Facts introduced:  {stats['total_facts_introduced']}")
    print(f"  Memory tests:      {stats['total_memory_tests']}")
    print(f"  Temporal updates:  {stats['total_updates']}")
    print(f"  WildChat convs:    {stats['total_wildchat_convs']}")
    print(f"  Total tokens:      {stats['total_tokens']:,}")
    print(SEP)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Local test for continual fact-learning preprocessing",
    )
    parser.add_argument(
        "--n-sessions", type=int, default=10,
        help="Number of sessions to generate",
    )
    parser.add_argument(
        "--use-wildchat", action="store_true",
        help="Load real WildChat data (requires datasets + internet)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    test_local(
        n_sessions=args.n_sessions,
        use_wildchat=args.use_wildchat,
        seed=args.seed,
    )
