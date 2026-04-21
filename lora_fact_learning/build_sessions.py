"""Build realistic sessions from WildChat for continual fact-learning.

Creates 100 sessions where each session:
  1. Contains real WildChat conversations (organic token volume)
  2. Has injected messages establishing user facts naturally
  3. Includes memory-test prompts in later sessions
  4. Has facts that evolve over time (tool migrations, preference changes)
  5. Extracts structured facts for SFT training

Can run locally (downloads WildChat) or on Modal (uses cached data).

Local test:
    python lora_fact_learning/build_sessions.py --test --n-sessions 10
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field


# ---------------------------------------------------------------------------
# User persona — persists and evolves across all sessions
# ---------------------------------------------------------------------------

@dataclass
class Fact:
    subject: str
    relation: str
    obj: str
    session_introduced: int = 0
    session_updated: int | None = None
    superseded_by: str | None = None

    def to_dict(self):
        return {"s": self.subject, "r": self.relation, "o": self.obj}


@dataclass
class UserPersona:
    """The user's identity, evolving over 100 sessions."""

    # These define the full persona — each gets introduced in a specific session
    # and some get updated later to test temporal learning
    identity: list[Fact] = field(default_factory=list)

    @classmethod
    def build(cls, n_sessions: int = 100) -> "UserPersona":
        """Build a persona with facts spread evenly across all sessions."""
        p = cls()
        rng = random.Random(99)

        # Core facts with fixed session assignments
        core = [
            Fact("the user", "name is", "Aayush", 0),
            Fact("Aayush", "works at", "Autosana", 0),
            Fact("Autosana", "builds", "AI-powered QA testing for mobile and web apps", 0),
            Fact("Aayush", "is based in", "San Francisco", 0),
            Fact("Aayush", "primary language is", "Python", 1),
            Fact("Aayush", "editor is", "Cursor IDE", 1),
            Fact("Aayush", "uses", "Modal for GPU compute", 2),
            Fact("Aayush", "uses", "uv for Python package management", 2),
            Fact("the Autosana backend", "is built with", "FastAPI", 3),
            Fact("Autosana", "uses", "Supabase for database and auth", 3),
            Fact("Autosana", "deploys to", "Render for web services", 4),
            Fact("Autosana", "uses", "React Native for the mobile app", 4),
            Fact("the Autosana CI/CD", "runs on", "GitHub Actions", 5),
            Fact("Priya Nakamura", "is", "the iOS engineer on the team", 5),
            Fact("Marcus Chen", "is", "the backend lead at Autosana", 6),
            Fact("Lena Hofmann", "is", "the product designer", 7),
            Fact("Carlos Rodriguez", "is", "the QA lead at Autosana", 8),
            Fact("Aayush", "prefers", "concise responses without emojis", 8),
            Fact("Aayush", "prefers", "type hints in all Python code", 9),
            Fact("Aayush", "dislikes", "unnecessary comments that narrate code", 9),
        ]

        # Procedurally generated facts to fill every session
        team_members = [
            ("Sofia Santos", "frontend engineer"), ("Raj Singh", "data engineer"),
            ("Elena Petrova", "security engineer"), ("David Okafor", "DevOps engineer"),
            ("Amara Adeyemi", "technical writer"), ("Kenji Yamamoto", "Android developer"),
            ("Anya Lindgren", "product manager"), ("Ibrahim Al-Rashid", "SRE"),
            ("Chloe Whitfield", "UX researcher"), ("Vikram Patel", "staff engineer"),
            ("Nina Reyes", "intern"), ("Tomás Berg", "contract designer"),
            ("Zara Kim", "growth engineer"), ("Felix Johansson", "platform engineer"),
            ("Ingrid Hofmann", "data scientist"), ("Dante Tanaka", "mobile lead"),
        ]
        tools_infra = [
            ("Autosana's cache layer", "uses", "Redis with a 1-hour TTL"),
            ("the search service", "is built with", "Elasticsearch"),
            ("Autosana's message queue", "uses", "Redis Streams for async jobs"),
            ("the ML inference service", "runs on", "Modal serverless GPUs"),
            ("Autosana's CDN", "is", "Cloudflare"),
            ("the test fixtures", "are stored in", "S3-compatible object storage"),
            ("the notification system", "uses", "Firebase Cloud Messaging"),
            ("the websocket server", "is built with", "FastAPI WebSockets"),
            ("the admin dashboard", "is built with", "Next.js and Tailwind"),
            ("the Autosana CLI", "is written in", "Python with Click"),
            ("the screenshot diffing", "uses", "Resemble.js for visual comparison"),
            ("the device farm", "supports", "iOS 16+ and Android 12+"),
            ("the API docs", "are generated with", "Swagger/OpenAPI 3.0"),
            ("the feature flag system", "uses", "LaunchDarkly"),
            ("the analytics pipeline", "is built with", "dbt and BigQuery"),
            ("Autosana's auth", "uses", "Supabase Auth with PKCE flow"),
        ]
        preferences = [
            ("Aayush", "prefers", "dataclasses over plain dicts for structured data"),
            ("Aayush", "prefers", "cosine LR scheduling with warmup for training"),
            ("Aayush", "always uses", "bfloat16 dtype for model training"),
            ("Aayush", "prefers", "conventional commits (feat:, fix:, chore:)"),
            ("Aayush", "prefers", "absolute imports grouped by stdlib/third-party/local"),
            ("Aayush", "prefers", "pytest over unittest"),
            ("Aayush", "prefers", "snake_case in Python, camelCase in TypeScript"),
            ("Aayush", "prefers", "structured JSON logging in production"),
            ("Aayush", "prefers", "small PRs under 400 lines with clear descriptions"),
            ("Aayush", "prefers", "async/await over threads for I/O-bound work"),
        ]
        research = [
            ("Aayush", "is researching", "continual learning for LLMs"),
            ("Aayush's LoRA configs", "typically use", "rank 32, alpha 64"),
            ("Aayush", "runs ML experiments on", "Modal A100-80GB GPUs"),
            ("O-LoRA", "works by", "constraining new adapters to be orthogonal to previous task subspaces"),
            ("Aayush", "discovered that", "gradient masking doesn't work with Adam — must mask weight updates"),
            ("Aayush", "found that", "EWC with lambda=1e7 gives zero forgetting with 98% learning"),
            ("Aayush", "found that", "LoRA can teach novel facts with 93% completion accuracy"),
            ("Aayush", "uses", "Qwen 3.5-35B-A3B for fact-learning experiments"),
        ]
        personal = [
            ("Aayush", "went to", "University of Michigan"),
            ("Aayush's dog", "is named", "Koda, a golden retriever"),
            ("Aayush", "favorite drink is", "oat milk latte"),
            ("Aayush", "prefers working", "late at night, between 10pm and 3am"),
            ("Aayush", "manages tasks with", "Linear for project management"),
            ("Autosana's monitoring", "uses", "Logfire for observability"),
            ("Autosana's error tracking", "uses", "Sentry"),
            ("the Autosana API", "rate limit is", "120 requests per minute"),
            ("the Autosana database", "uses", "PostgreSQL via Supabase"),
            ("the Autosana staging env", "is at", "staging.autosana.dev"),
            ("the Autosana test runner", "uses", "Appium for mobile device automation"),
            ("the team's PR rule", "is", "under 400 lines changed, reviewed within 24 hours"),
        ]
        discoveries = [
            ("Aayush", "learned that", "Unsloth gives 12x speedup on MoE training"),
            ("Aayush", "learned that", "flash-linear-attention enables the Qwen fast path"),
            ("Aayush", "learned that", "the eval PPL bug was caused by padding tokens in labels"),
            ("a bug in the auth service", "was caused by", "stale JWT tokens after refresh"),
            ("a bug in the test runner", "was caused by", "Appium session timeout set too low"),
            ("a bug in the billing service", "was caused by", "floating point precision in currency conversion"),
            ("the API latency spike", "was caused by", "N+1 queries in the dashboard endpoint"),
            ("the mobile crash", "was caused by", "a race condition in the websocket reconnect logic"),
            ("the deploy failure", "was caused by", "a missing environment variable in the Render config"),
            ("Aayush", "learned that", "merge-and-retrain works better than keeping one adapter across stages"),
            ("Aayush", "learned that", "context-based memory systems top out at ~92% on LOCOMO"),
            ("Aayush", "learned that", "weight-based learning could complement retrieval-based memory"),
            ("the signup flow", "was fixed by", "adding rate limiting to the OTP endpoint"),
            ("the search latency", "was reduced by", "adding an Elasticsearch index on the title field"),
            ("the CI build time", "was cut by", "switching to parallel test execution"),
            ("the memory usage", "was reduced by", "streaming large file uploads instead of buffering"),
            ("Aayush", "learned that", "QLoRA is not recommended for MoE models due to quantization noise"),
            ("Aayush", "learned that", "transformers v5 is required for Qwen3.5 support"),
            ("Aayush", "learned that", "gradient checkpointing trades compute for memory"),
            ("Aayush", "learned that", "cosine scheduling with warmup prevents early training instability"),
        ]
        project_details = [
            ("the Autosana pricing", "is", "$99/month for starter, $499 for pro, custom for enterprise"),
            ("the Autosana free tier", "allows", "100 test runs per month"),
            ("the v2 API", "was released in", "January 2025"),
            ("the mobile SDK", "supports", "iOS 16+ and Android 12+"),
            ("the Autosana docs", "are hosted at", "docs.autosana.dev"),
            ("the Autosana status page", "is at", "status.autosana.dev"),
            ("the production database", "is hosted in", "us-east-1 on Supabase"),
            ("the backup schedule", "is", "daily snapshots retained for 30 days"),
            ("the on-call rotation", "is", "weekly, currently Marcus then Priya then David"),
            ("the sprint length", "is", "2 weeks, starting Monday"),
            ("the team standup", "is at", "10am Pacific, Mon-Fri"),
            ("the retrospective", "is", "every other Friday at 2pm Pacific"),
            ("the deploy window", "is", "Tuesday and Thursday, 10am-2pm Pacific"),
            ("the Autosana Slack", "has channels for", "#eng, #incidents, #product, #random"),
            ("the incident severity levels", "are", "P0 (all hands), P1 (on-call), P2 (next sprint), P3 (backlog)"),
            ("the code freeze", "happens", "48 hours before any major launch"),
        ]
        client_details = [
            ("client Meridian Labs", "uses Autosana for", "regression testing their healthcare app"),
            ("client Novacore", "uses Autosana for", "automated smoke tests on every deploy"),
            ("client Petal Finance", "uses Autosana for", "compliance testing of their banking UI"),
            ("client Helios Analytics", "uses Autosana for", "cross-browser testing of dashboards"),
            ("the Meridian Labs contact", "is", "Sarah Park, VP of Engineering"),
            ("the Novacore contract", "is worth", "$24K/year, renews in June"),
            ("Petal Finance", "requested", "SOC 2 compliance documentation by Q3"),
            ("the biggest client", "is", "Meridian Labs with 5000 test runs/month"),
            ("client Stratos Cloud", "uses Autosana for", "load testing their SaaS platform"),
            ("client Nextera Bio", "uses Autosana for", "accessibility testing their patient portal"),
            ("the Stratos Cloud contact", "is", "Tom Bergstrom, CTO"),
            ("the Nextera Bio contract", "is worth", "$36K/year, signed in March"),
            ("client Luminos Energy", "uses Autosana for", "testing their IoT device dashboard"),
            ("client Clearpath Robotics", "uses Autosana for", "testing their fleet management UI"),
            ("the total ARR", "is", "approximately $450K as of Q1 2025"),
            ("the churn rate", "is", "less than 5% quarterly"),
        ]
        environment_details = [
            ("the production Redis", "runs on", "a 4GB instance with maxmemory-policy allkeys-lru"),
            ("the staging database", "resets", "every Sunday night from a prod snapshot"),
            ("the Docker base image", "is", "python:3.11-slim-bookworm"),
            ("the minimum test coverage", "is", "80% for new code, 60% overall"),
            ("the max response time SLA", "is", "200ms for p99 on the API"),
            ("the error budget", "is", "99.9% uptime, roughly 43 min downtime/month"),
            ("the log retention", "is", "30 days in Logfire, 90 days in cold storage"),
            ("the secret management", "uses", "Doppler for environment variables"),
            ("the DNS provider", "is", "Cloudflare"),
            ("the SSL certificates", "are managed by", "Let's Encrypt via Caddy"),
            ("the database connection pool", "is set to", "max 20 connections per worker"),
            ("the background job queue", "processes", "up to 50 jobs per minute per worker"),
            ("the image upload limit", "is", "10MB per file, 50MB per batch"),
            ("the session timeout", "is", "30 minutes of inactivity"),
            ("the password policy", "requires", "12+ chars, one uppercase, one number"),
            ("the API versioning strategy", "is", "URL-based: /api/v1/, /api/v2/"),
        ]
        workflow_details = [
            ("the release process", "is", "PR -> review -> staging deploy -> QA -> prod"),
            ("hotfixes", "skip", "the staging step and go direct to prod with P0 approval"),
            ("the branching strategy", "is", "trunk-based with short-lived feature branches"),
            ("the commit convention", "is", "conventional commits: feat:, fix:, chore:, docs:"),
            ("database migrations", "use", "alembic with auto-generate from SQLAlchemy models"),
            ("the API contract tests", "run on", "every PR via GitHub Actions"),
            ("the E2E test suite", "takes", "about 12 minutes to run on CI"),
            ("the load test", "simulates", "1000 concurrent users for 10 minutes"),
            ("the security scan", "runs", "Snyk on every PR and weekly on main"),
            ("the dependency update", "uses", "Renovate Bot with auto-merge for patch versions"),
            ("the postmortem template", "is in", "Notion under the Incidents database"),
            ("the design handoff", "uses", "Figma with dev mode annotations"),
            ("the A/B test framework", "is", "custom-built on top of LaunchDarkly"),
            ("the user feedback", "goes to", "a Slack channel #user-feedback via Intercom"),
            ("the analytics events", "follow", "the event_name + properties pattern"),
            ("the error alerting", "fires on", "5xx rate > 1% over 5 minutes"),
        ]

        # Distribute all facts across sessions evenly
        make_fact = lambda t, si: Fact(t[0], t[1], t[2], si)
        all_pools = [
            (team_members, lambda t, si: Fact(t[0], "is", f"{t[1]} at Autosana", si)),
            (tools_infra, make_fact),
            (preferences, make_fact),
            (research, make_fact),
            (personal, make_fact),
            (discoveries, make_fact),
            (project_details, make_fact),
            (client_details, make_fact),
            (environment_details, make_fact),
            (workflow_details, make_fact),
        ]

        # Generate additional facts procedurally to fill all sessions
        endpoints = [
            f"/api/v2/{e}" for e in [
                "users", "projects", "test-runs", "devices", "screenshots",
                "reports", "webhooks", "billing", "teams", "invitations",
                "notifications", "settings", "integrations", "artifacts", "logs",
            ]
        ]
        endpoint_facts = [
            (f"the {e.split('/')[-1]} endpoint", "is at", e) for e in endpoints
        ]

        env_vars = [
            ("DATABASE_URL", "is set to", "the Supabase connection string"),
            ("REDIS_URL", "points to", "the production Redis cluster"),
            ("SENTRY_DSN", "is configured for", "the autosana-backend project"),
            ("MODAL_TOKEN_ID", "is stored in", "Doppler under the ML workspace"),
            ("STRIPE_SECRET_KEY", "is stored in", "Doppler under the billing workspace"),
            ("SUPABASE_SERVICE_KEY", "is used for", "server-side auth operations"),
            ("APPIUM_HOST", "points to", "the device farm at devices.autosana.dev"),
            ("LOG_LEVEL", "is set to", "INFO in production, DEBUG in staging"),
            ("WORKER_CONCURRENCY", "is set to", "4 in production"),
            ("MAX_UPLOAD_SIZE_MB", "is set to", "50"),
        ]
        env_var_facts = [(f"env var {e[0]}", e[1], e[2]) for e in env_vars]

        model_facts = [
            ("Aayush", "benchmarked", "Qwen3.5-35B-A3B at 93% fact completion accuracy"),
            ("Aayush", "benchmarked", "SuperMemory at 85.2% on LongMemEval"),
            ("Aayush", "benchmarked", "ByteRover 2.0 at 92.2% on LOCOMO"),
            ("Aayush", "wants to test", "whether O-LoRA can retain session 1 facts after 100 sessions"),
            ("Aayush", "wants to test", "how weight-based memory compares to retrieval-based memory"),
            ("the training pipeline", "uses", "Unsloth for 12x faster MoE training"),
            ("the training pipeline", "uses", "flash-linear-attention for Qwen fast path"),
            ("the eval pipeline", "measures", "fact completion, QA accuracy, and reference PPL"),
            ("the retention matrix", "tracks", "per-session accuracy after each training stage"),
            ("the orthogonality loss", "penalizes", "overlap between current and previous LoRA A matrices"),
        ]

        meeting_notes = [
            ("Q1 planning", "decided to", "focus on enterprise features and SOC 2 compliance"),
            ("the design review", "concluded that", "the test results page needs a complete redesign"),
            ("the architecture review", "decided to", "split the monolith into auth, billing, and core services"),
            ("the performance review", "identified", "the screenshot diffing as the main bottleneck"),
            ("the security audit", "found", "3 medium-severity issues, all fixed within a week"),
            ("the customer advisory board", "requested", "Slack integration and scheduled test runs"),
            ("the board meeting", "set", "the Series A fundraising target for Q3 2025"),
            ("the team offsite", "decided to", "adopt OKRs starting next quarter"),
            ("the retrospective", "identified", "flaky tests as the top developer pain point"),
            ("the product roadmap", "prioritizes", "Android support, then Slack integration, then scheduled runs"),
        ]

        all_pools.extend([
            (endpoint_facts, make_fact),
            (env_var_facts, make_fact),
            (model_facts, make_fact),
            (meeting_notes, make_fact),
        ])

        # Flatten all pools into a single ordered list of facts
        all_fact_items = []
        # Round-robin across pools to interleave categories
        max_pool_len = max(len(pool) for pool, _ in all_pools)
        for item_idx in range(max_pool_len):
            for pool, factory in all_pools:
                if item_idx < len(pool):
                    all_fact_items.append((pool[item_idx], factory))

        # Distribute across sessions 10..n_sessions, 2-4 facts each
        extra_facts = []
        cursor = 0
        for si in range(10, min(n_sessions, 100)):
            n_facts_this_session = rng.randint(2, 3)
            for _ in range(n_facts_this_session):
                if cursor < len(all_fact_items):
                    item, factory = all_fact_items[cursor]
                    extra_facts.append(factory(item, si))
                    cursor += 1

        p.identity = core + extra_facts

        # Temporal updates
        p.identity.extend([
            Fact("Autosana", "migrated deployment from", "Render to Fly.io for lower latency",
                 session_introduced=40, superseded_by="Fly.io"),
            Fact("Autosana", "deploys to", "Fly.io for web services", session_introduced=40),

            Fact("Yuki Tanaka", "joined as", "ML engineer at Autosana", session_introduced=50),

            Fact("Aayush", "switched monitoring from", "Logfire to Datadog",
                 session_introduced=60, superseded_by="Datadog"),
            Fact("Autosana's monitoring", "now uses", "Datadog for observability",
                 session_introduced=60),

            Fact("the Autosana database", "migrated to", "CockroachDB for multi-region",
                 session_introduced=70, superseded_by="CockroachDB"),

            Fact("Aayush", "switched editor from", "Cursor to Windsurf",
                 session_introduced=80, superseded_by="Windsurf"),
        ])

        return p

    def facts_known_at(self, session_idx: int) -> list[Fact]:
        """Return all facts the model should know at a given session."""
        known = {}
        for f in self.identity:
            if f.session_introduced <= session_idx:
                key = (f.subject, f.relation)
                known[key] = f
        return list(known.values())

    def new_facts_at(self, session_idx: int) -> list[Fact]:
        """Return facts introduced at exactly this session."""
        return [f for f in self.identity if f.session_introduced == session_idx]


# ---------------------------------------------------------------------------
# Message injection templates — how facts get mentioned in conversation
# ---------------------------------------------------------------------------

INJECTION_TEMPLATES = {
    "name is": [
        "By the way, my name is {o}.",
        "I'm {o}, just so you know.",
    ],
    "works at": [
        "I work at {o} — we're building something pretty cool.",
        "At {o}, where I work, we need to...",
        "This is for my work at {o}.",
    ],
    "builds": [
        "{s} builds {o}.",
        "What we build at {s}: {o}.",
    ],
    "is based in": [
        "I'm based in {o}, so timezone-wise...",
        "Here in {o}, it's pretty late but I'm still coding.",
    ],
    "primary language is": [
        "I mostly write {o}, so keep examples in that.",
        "Can you show this in {o}? That's what I use.",
    ],
    "editor is": [
        "I'm using {o} for this, just FYI.",
    ],
    "uses": [
        "We use {o} for this.",
        "I've been using {o} — works great.",
        "This needs to work with {o}.",
    ],
    "is built with": [
        "Our backend is {o}, so it needs to be compatible.",
        "The {s} uses {o}.",
    ],
    "deploys to": [
        "We deploy to {o}, so make sure the config works there.",
        "This will run on {o}.",
    ],
    "is": [
        "{s} is {o}.",
        "Just so you know, {s} is {o}.",
    ],
    "prefers": [
        "Oh, and I prefer {o}.",
        "Please remember I prefer {o}.",
        "One thing — I prefer {o}.",
    ],
    "dislikes": [
        "Please don't do {o} in the code.",
        "I really dislike {o}, avoid that.",
    ],
    "always uses": [
        "Make sure to use {o} — I always do.",
    ],
    "typically use": [
        "For this I typically use {o}.",
    ],
    "is researching": [
        "I've been researching {o} lately.",
        "My current research focus is {o}.",
    ],
    "discovered that": [
        "Something I discovered recently: {o}.",
        "Fun fact I learned: {o}.",
    ],
    "found that": [
        "In my experiments I found that {o}.",
    ],
    "went to": [
        "I went to {o} for college, actually.",
    ],
    "is named": [
        "{s} is named {o}.",
    ],
    "favorite drink is": [
        "Grab me an {o} while I debug this, haha.",
    ],
    "prefers working": [
        "I usually work {o}, sorry for the late message.",
    ],
    "manages tasks with": [
        "I track everything in {o}.",
        "Can you check our {o} board?",
    ],
    "rate limit is": [
        "Our API rate limit is {o}.",
    ],
    "joined as": [
        "{s} just {r} {o}.",
    ],
    "migrated from": [
        "Big news — we just {r} {o}.",
        "Update: {s} {r} {o}.",
    ],
    "migrated to": [
        "We migrated to {o} — please update anything that references the old setup.",
    ],
    "switched from": [
        "I {r} {o}. Update your notes.",
    ],
    "switched editor to": [
        "I've {r} {o}. Using that now.",
    ],
    "now uses": [
        "{s} {r} {o}.",
    ],
}

DEFAULT_INJECTION = [
    "FYI: {s} {r} {o}.",
    "Just wanted to mention — {s} {r} {o}.",
]


def _inject_message(fact: Fact, rng: random.Random) -> str:
    """Generate a natural-sounding user message that establishes a fact."""
    templates = INJECTION_TEMPLATES.get(fact.relation, DEFAULT_INJECTION)
    template = rng.choice(templates)
    return template.format(s=fact.subject, r=fact.relation, o=fact.obj)


# ---------------------------------------------------------------------------
# Memory-test prompts — eval questions that require cross-session recall
# ---------------------------------------------------------------------------

MEMORY_TEST_TEMPLATES = {
    "name is": [
        ("What's my name?", "{o}"),
        ("Do you remember my name?", "{o}"),
    ],
    "works at": [
        ("Where do I work?", "{o}"),
        ("What company am I at?", "{o}"),
    ],
    "builds": [
        ("What does {s} build?", "{o}"),
        ("Remind me what {s} does?", "{o}"),
    ],
    "is based in": [
        ("What city am I in?", "{o}"),
        ("Where am I based?", "{o}"),
    ],
    "primary language is": [
        ("What's my primary programming language?", "{o}"),
        ("What language should you default to for examples?", "{o}"),
    ],
    "editor is": [
        ("What IDE/editor do I use?", "{o}"),
    ],
    "uses": [
        ("What does {s} use?", "{o}"),
        ("What tool does {s} rely on?", "{o}"),
    ],
    "is built with": [
        ("What's the {s} built with?", "{o}"),
    ],
    "deploys to": [
        ("Where do we deploy?", "{o}"),
    ],
    "is": [
        ("Who is {s}?", "{o}"),
    ],
    "prefers": [
        ("What's my preference for this?", "{s} prefers {o}"),
        ("How do I like things done?", "{o}"),
    ],
    "is researching": [
        ("What am I currently researching?", "{o}"),
    ],
    "went to": [
        ("Where did I go to college?", "{o}"),
    ],
    "is named": [
        ("What's my dog's name?", "{o}"),
    ],
    "favorite drink is": [
        ("What's my go-to drink?", "{o}"),
    ],
    "manages tasks with": [
        ("What tool do I use for project management?", "{o}"),
    ],
    "now uses": [
        ("What does {s} use now?", "{o}"),
    ],
    "learned that": [
        ("What did {s} learn recently?", "{o}"),
    ],
    "was caused by": [
        ("What caused {s}?", "{o}"),
    ],
    "was fixed by": [
        ("How was {s} fixed?", "{o}"),
    ],
    "is at": [
        ("Where is {s}?", "{o}"),
    ],
    "uses Autosana for": [
        ("What does {s} use Autosana for?", "{o}"),
    ],
    "is worth": [
        ("What is {s} worth?", "{o}"),
    ],
    "runs on": [
        ("What does {s} run on?", "{o}"),
    ],
    "are generated with": [
        ("What are {s} generated with?", "{o}"),
    ],
    "rate limit is": [
        ("What is {s}?", "{o}"),
    ],
    "typically use": [
        ("What do {s} typically use?", "{o}"),
    ],
}


def build_memory_tests(persona: UserPersona, session_idx: int, rng: random.Random) -> list[dict]:
    """Generate memory-test prompts for eval at a given session.

    Only tests facts introduced at LEAST 3 sessions ago (not just learned).
    """
    # "is" template only makes sense for people (names with spaces)
    person_names = {"Sofia Santos", "Raj Singh", "Elena Petrova", "David Okafor",
                    "Amara Adeyemi", "Kenji Yamamoto", "Anya Lindgren", "Ibrahim Al-Rashid",
                    "Chloe Whitfield", "Vikram Patel", "Nina Reyes", "Tomás Berg",
                    "Zara Kim", "Felix Johansson", "Ingrid Hofmann", "Dante Tanaka",
                    "Priya Nakamura", "Marcus Chen", "Lena Hofmann", "Carlos Rodriguez",
                    "Yuki Tanaka"}
    tests = []
    for fact in persona.facts_known_at(session_idx):
        if fact.session_introduced > session_idx - 3:
            continue
        if fact.superseded_by:
            continue

        # Only use "is" template for known people
        if fact.relation == "is" and fact.subject not in person_names:
            continue

        templates = MEMORY_TEST_TEMPLATES.get(fact.relation)
        if not templates:
            continue

        q_template, a_template = rng.choice(templates)
        question = q_template.format(s=fact.subject, o=fact.obj, context="this")
        answer = a_template.format(s=fact.subject, r=fact.relation, o=fact.obj)

        tests.append({
            "prompt": f"User: {question}\nAssistant:",
            "gold": fact.obj,
            "question": question,
            "answer": answer,
            "fact_session": fact.session_introduced,
            "test_session": session_idx,
            "gap": session_idx - fact.session_introduced,
        })

    rng.shuffle(tests)
    return tests[:10]


# ---------------------------------------------------------------------------
# Session builder
# ---------------------------------------------------------------------------

@dataclass
class Session:
    session_id: int
    conversations: list[dict]
    injected_facts: list[dict]
    memory_tests: list[dict]
    extracted_facts: list[dict]
    training_texts: list[str]
    token_count: int
    temporal_updates: list[dict]

    def to_dict(self):
        return asdict(self)


def build_sessions(
    wildchat_conversations: list[dict] | None = None,
    n_sessions: int = 100,
    convs_per_session: int = 15,
    n_reps: int = 5,
) -> list[dict]:
    """Build sessions from WildChat conversations + persona injection.

    Args:
        wildchat_conversations: List of WildChat conversations. Each is a dict
            with a "messages" key containing list of {"from": "human"/"gpt", "value": str}.
            If None, generates placeholder conversations for testing.
        n_sessions: Number of sessions to generate.
        convs_per_session: Real conversations per session.
        n_reps: Repetitions for training text generation.
    """
    rng = random.Random(42)
    persona = UserPersona.build()

    # Prepare WildChat conversations
    if wildchat_conversations is None:
        wildchat_conversations = _generate_placeholder_conversations(
            n_sessions * convs_per_session, rng
        )

    rng.shuffle(wildchat_conversations)
    sessions = []

    for si in range(n_sessions):
        # Grab this session's real conversations
        start = si * convs_per_session
        end = min(start + convs_per_session, len(wildchat_conversations))
        session_convs = wildchat_conversations[start:end] if start < len(wildchat_conversations) else []

        # Get new facts for this session
        new_facts = persona.new_facts_at(si)

        # Inject fact-establishing messages into conversations
        injected = []
        augmented_convs = []
        for conv in session_convs:
            augmented_convs.append(conv)

        # Add fact-establishing messages as standalone micro-conversations
        for fact in new_facts:
            msg = _inject_message(fact, rng)
            injected.append(fact.to_dict())

            # Create a mini-conversation where the user mentions this fact
            response = _generate_assistant_ack(fact, rng)
            augmented_convs.append({
                "messages": [
                    {"from": "human", "value": msg},
                    {"from": "gpt", "value": response},
                ],
                "injected": True,
            })

        # Check for temporal updates
        temporal_updates = []
        for fact in new_facts:
            if fact.superseded_by:
                temporal_updates.append({
                    "old_value": fact.relation.split("from ")[-1].split(" to ")[0] if "from" in fact.relation else "",
                    "new_value": fact.superseded_by,
                    "message": _inject_message(fact, rng),
                    "fact": fact.to_dict(),
                })

        # Build memory tests (only after enough sessions)
        memory_tests = []
        if si >= 5:
            memory_tests = build_memory_tests(persona, si, rng)

        # Calculate token count
        token_count = 0
        for conv in augmented_convs:
            for msg in conv.get("messages", []):
                token_count += len(msg.get("value", "").split())

        # Extract training facts and generate phrasings
        all_session_facts = [f.to_dict() for f in new_facts]
        training_texts = _build_training_texts(all_session_facts, augmented_convs, n_reps)

        sessions.append({
            "session_id": si + 1,
            "n_conversations": len(augmented_convs),
            "token_count": token_count,
            "injected_facts": injected,
            "temporal_updates": temporal_updates,
            "memory_tests": memory_tests,
            "facts": all_session_facts,
            "training_texts": training_texts,
            "conversations": [
                {
                    "messages": c.get("messages", [])[:6],  # Truncate for JSON size
                    "injected": c.get("injected", False),
                }
                for c in augmented_convs[:10]  # Keep first 10 for inspection
            ],
        })

    return sessions


def _generate_assistant_ack(fact: Fact, rng: random.Random) -> str:
    """Generate a natural assistant acknowledgment of a user fact."""
    acks = [
        f"Got it, I'll remember that.",
        f"Noted! I'll keep that in mind.",
        f"Thanks for letting me know.",
        f"Understood — I'll make sure to account for that.",
        f"Good to know, thanks for sharing.",
    ]
    return rng.choice(acks)


def _build_training_texts(
    facts: list[dict],
    conversations: list[dict],
    n_reps: int = 5,
) -> list[str]:
    """Build training texts: fact phrasings + conversation context."""
    texts = []

    # Structured fact phrasings (repeated for learning signal)
    for _ in range(n_reps):
        for fact in facts:
            s, r, o = fact["s"], fact["r"], fact["o"]
            texts.extend([
                f"{s} {r} {o}.",
                f"Remember: {s} {r} {o}.",
                f"Fact: {s} {r} {o}.",
                f"It is known that {s} {r} {o}.",
            ])

    # Raw conversation snippets (for organic context, once each)
    for conv in conversations[:5]:
        messages = conv.get("messages", [])
        snippet = "\n".join(
            f"{'User' if m['from'] == 'human' else 'Assistant'}: {m['value'][:300]}"
            for m in messages[:4]
        )
        if len(snippet) > 100:
            texts.append(snippet)

    return texts


def _generate_placeholder_conversations(n: int, rng: random.Random) -> list[dict]:
    """Generate placeholder conversations for local testing (no WildChat)."""
    topics = [
        ("How do I set up a FastAPI project?", "Here's a basic FastAPI setup..."),
        ("Can you help me write a Python decorator?", "Sure, here's a decorator pattern..."),
        ("What's the best way to handle errors in async Python?", "For async error handling..."),
        ("Help me optimize this SQL query", "Let me analyze your query..."),
        ("How do I deploy a Docker container?", "Here are the steps for Docker deployment..."),
        ("Write a React component for a login form", "Here's a login form component..."),
        ("Explain the difference between REST and GraphQL", "REST and GraphQL differ in several ways..."),
        ("How do I set up CI/CD with GitHub Actions?", "Here's a GitHub Actions workflow..."),
        ("Help me debug this memory leak", "Let's trace the memory leak..."),
        ("What's the best testing framework for Python?", "For Python testing, pytest is..."),
        ("How do I implement authentication with JWT?", "JWT authentication involves..."),
        ("Can you help me with Kubernetes deployment?", "For Kubernetes deployment..."),
        ("Write a data migration script", "Here's a migration script..."),
        ("How do I set up monitoring with Prometheus?", "Prometheus monitoring setup..."),
        ("Help me design a database schema", "For this schema, consider..."),
    ]

    convs = []
    for i in range(n):
        q, a = rng.choice(topics)
        convs.append({
            "messages": [
                {"from": "human", "value": q},
                {"from": "gpt", "value": a},
            ],
        })
    return convs


# ---------------------------------------------------------------------------
# Local test
# ---------------------------------------------------------------------------

def print_session_sample(sessions: list[dict], session_idx: int):
    """Print a detailed view of one session for inspection."""
    s = sessions[session_idx]
    print(f"\n{'=' * 70}")
    print(f"SESSION {s['session_id']}")
    print(f"  Conversations: {s['n_conversations']}, Tokens: {s['token_count']:,}")
    print(f"  New facts: {len(s['facts'])}")
    print(f"  Memory tests: {len(s['memory_tests'])}")
    print(f"  Training texts: {len(s['training_texts'])}")
    print(f"  Temporal updates: {len(s['temporal_updates'])}")

    if s["facts"]:
        print(f"\n  NEW FACTS:")
        for f in s["facts"]:
            print(f"    {f['s']} | {f['r']} | {f['o']}")

    if s["temporal_updates"]:
        print(f"\n  TEMPORAL UPDATES:")
        for u in s["temporal_updates"]:
            print(f"    {u['message']}")

    if s["memory_tests"]:
        print(f"\n  MEMORY TESTS:")
        for t in s["memory_tests"][:5]:
            print(f"    Q: {t['question']}")
            print(f"    A: {t['gold']} (from session {t['fact_session'] + 1}, gap={t['gap']})")

    if s["conversations"]:
        print(f"\n  SAMPLE CONVERSATIONS:")
        for conv in s["conversations"][:3]:
            injected = " [INJECTED]" if conv.get("injected") else ""
            msgs = conv.get("messages", [])
            if msgs:
                print(f"    User{injected}: {msgs[0]['value'][:100]}")
                if len(msgs) > 1:
                    print(f"    Asst: {msgs[1]['value'][:100]}")
            print()


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Run local test with placeholder data")
    parser.add_argument("--n-sessions", type=int, default=100)
    parser.add_argument("--save", type=str, default=None, help="Save sessions to JSON file")
    args = parser.parse_args()

    if args.test:
        print("Building sessions with placeholder conversations...")
        sessions = build_sessions(n_sessions=args.n_sessions)

        total_facts = sum(len(s["facts"]) for s in sessions)
        total_tokens = sum(s["token_count"] for s in sessions)
        total_tests = sum(len(s["memory_tests"]) for s in sessions)
        total_training = sum(len(s["training_texts"]) for s in sessions)

        print(f"\nSummary: {len(sessions)} sessions")
        print(f"  Total facts: {total_facts}")
        print(f"  Total tokens: {total_tokens:,}")
        print(f"  Total memory tests: {total_tests}")
        print(f"  Total training texts: {total_training}")

        # Show key sessions
        for idx in [0, 4, 9, 19, 39, 49, 59, 69, 79, 99]:
            if idx < len(sessions):
                print_session_sample(sessions, idx)

        # Show retention requirements
        print(f"\n{'=' * 70}")
        print("RETENTION REQUIREMENTS (what the model must remember):")
        persona = UserPersona.build()
        for session_idx in [20, 50, 80, 99]:
            if session_idx >= len(sessions):
                continue
            known = persona.facts_known_at(session_idx)
            print(f"\n  At session {session_idx + 1}: {len(known)} facts known")
            for f in known[:5]:
                print(f"    {f.subject} {f.relation} {f.obj}")
            if len(known) > 5:
                print(f"    ... and {len(known) - 5} more")

        if args.save:
            with open(args.save, "w") as f:
                json.dump(sessions, f, indent=2)
            print(f"\nSaved to {args.save}")
    else:
        print("Use --test for local testing or run via run_continual_facts.py for Modal")
        sys.exit(1)
