from __future__ import annotations

from dataclasses import dataclass

from app.services.semantic_matching.schemas import (
    RelationshipCategory,
    SemanticRelevanceLabel,
)


@dataclass(frozen=True)
class EvaluationPair:
    """Manually labeled candidate-job text pair for semantic evaluation."""

    pair_id: str
    category: RelationshipCategory
    expected_label: SemanticRelevanceLabel
    candidate_text: str
    job_text: str
    rationale: str


# Manually curated, human-labeled dataset (44 pairs).
# Intentionally includes:
# - Strong matches with minimal keyword overlap (tests true semantic understanding)
# - Weak matches with high keyword overlap (tests false-positive resistance)
# - Transferable skills (moderate)
# - Unrelated technologies
# - Ambiguous / insufficient evidence cases
EVALUATION_DATASET: tuple[EvaluationPair, ...] = (
    # --- SKILLS (12 pairs) ---
    EvaluationPair(
        "SK-01",
        "skills",
        "strong",
        "Built REST APIs using Django and PostgreSQL.",
        "Experience developing backend services, HTTP interfaces, and relational database systems.",
        "Direct conceptual equivalence with almost zero shared exact keywords.",
    ),
    EvaluationPair(
        "SK-02",
        "skills",
        "strong",
        "Relational database schema design, indexing, and query optimization in PostgreSQL.",
        "Strong background in SQL data modeling, performance tuning, and RDBMS engineering.",
        "PostgreSQL/RDBMS equivalence expressed with different vocabulary.",
    ),
    EvaluationPair(
        "SK-03",
        "skills",
        "strong",
        "Cross-platform mobile application development with Flutter and Dart.",
        "Build unified iOS and Android client apps from a single codebase.",
        "Cross-platform mobile development synonym without naming Flutter.",
    ),
    EvaluationPair(
        "SK-04",
        "skills",
        "strong",
        "Server-side web development using FastAPI and SQLAlchemy.",
        "Backend engineering experience designing asynchronous Python web services and ORM persistence layers.",
        "Server-side/ORM conceptual equivalence.",
    ),
    EvaluationPair(
        "SK-05",
        "skills",
        "strong",
        "Automated CI/CD pipelines with GitHub Actions and Docker containerization.",
        "Release automation, continuous integration workflows, and containerized application deployment.",
        "DevOps/CI-CD conceptual equivalence.",
    ),
    EvaluationPair(
        "SK-06",
        "skills",
        "moderate",
        "Built backend APIs with Node.js, Express, and MongoDB.",
        "Develop Python FastAPI backend microservices backed by PostgreSQL.",
        "Transferable backend API concepts, different language and database stack.",
    ),
    EvaluationPair(
        "SK-07",
        "skills",
        "moderate",
        "Developed cross-platform mobile apps in React Native and TypeScript.",
        "Looking for a Flutter developer to build mobile applications for Android and iOS.",
        "Same mobile domain, different framework/language.",
    ),
    EvaluationPair(
        "SK-08",
        "skills",
        "weak",
        "Used Python scripts to clean marketing CSV spreadsheets in Excel and pandas.",
        "Develop embedded Python and C++ firmware drivers for real-time IoT robotics hardware.",
        "Shared keyword 'Python' but vastly different engineering domain.",
    ),
    EvaluationPair(
        "SK-09",
        "skills",
        "weak",
        "JavaScript frontend forms and CSS landing pages using basic HTML.",
        "Distributed systems engineer writing high-throughput Java JVM microservices and Kafka.",
        "Classic Java vs JavaScript lexical trap and web vs distributed backend gap.",
    ),
    EvaluationPair(
        "SK-10",
        "skills",
        "unrelated",
        "Backend Python, Django, FastAPI, PostgreSQL, and Docker.",
        "Certified dental hygienist with experience in patient scheduling and radiography.",
        "Completely unrelated profession.",
    ),
    EvaluationPair(
        "SK-11",
        "skills",
        "unrelated",
        "Mobile UI animations and state management using Flutter and Provider.",
        "Manage warehouse forklift inventory, freight logistics, and pallet dispatch.",
        "Completely unrelated profession.",
    ),
    EvaluationPair(
        "SK-12",
        "skills",
        "insufficient_evidence",
        "Familiar with modern technologies and fast learner.",
        "Strong engineering fundamentals required.",
        "Too vague to establish concrete technical compatibility.",
    ),
    # --- EXPERIENCE (12 pairs) ---
    EvaluationPair(
        "EX-01",
        "experience",
        "strong",
        "Built and maintained backend services handling 50k daily requests with JWT authentication.",
        "Develop server-side applications with secure user authentication and scalable request handling.",
        "Near-identical engineering responsibilities using distinct phrasing.",
    ),
    EvaluationPair(
        "EX-02",
        "experience",
        "strong",
        "Designed and implemented REST endpoints for order processing and invoicing.",
        "Architect HTTP APIs supporting e-commerce checkout and billing workflows.",
        "Order/invoice REST endpoints map directly to checkout/billing HTTP APIs.",
    ),
    EvaluationPair(
        "EX-03",
        "experience",
        "strong",
        "Migrated legacy monolith database to managed PostgreSQL with zero-downtime schema migrations.",
        "Lead relational database upgrades, Alembic/Flyway schema evolution, and production reliability.",
        "Database migration experience expressed differently.",
    ),
    EvaluationPair(
        "EX-04",
        "experience",
        "strong",
        "Wrote comprehensive pytest unit and integration test suites to prevent API regressions.",
        "Ensure backend quality through automated testing, integration suites, and CI verification.",
        "Testing & QA responsibility match.",
    ),
    EvaluationPair(
        "EX-05",
        "experience",
        "moderate",
        "Maintained internal admin dashboards built with React and REST APIs.",
        "Lead frontend architecture for high-traffic consumer design systems and WebGL graphics.",
        "Related frontend experience but noticeably higher scope and specialization.",
    ),
    EvaluationPair(
        "EX-06",
        "experience",
        "moderate",
        "Completed a 3-month software engineering internship fixing backend bugs in Django.",
        "Junior Backend Developer role building production Python APIs and writing tests.",
        "Relevant domain but internship scope vs full-time junior expectations.",
    ),
    EvaluationPair(
        "EX-07",
        "experience",
        "weak",
        "Managed cloud billing budgets and vendor procurement spreadsheets for engineering teams.",
        "Design cloud-native Kubernetes clusters, Terraform infrastructure, and autoscaling services.",
        "Shared keyword 'cloud' and 'engineering' without hands-on infra work.",
    ),
    EvaluationPair(
        "EX-08",
        "experience",
        "weak",
        "Supported software sales demos by configuring trial accounts and answering customer emails.",
        "Senior software engineer developing distributed backend storage engines in Rust.",
        "Shared word 'software' but sales support vs systems engineering.",
    ),
    EvaluationPair(
        "EX-09",
        "experience",
        "weak",
        "Operated WordPress blog themes and updated plugins for a small local bakery.",
        "Full-stack engineer building multi-tenant SaaS applications in TypeScript and PostgreSQL.",
        "Both involve websites, but vastly different technical depth.",
    ),
    EvaluationPair(
        "EX-10",
        "experience",
        "unrelated",
        "Taught high school mathematics and prepared weekly calculus lesson plans.",
        "Architect low-latency payment processing APIs and webhook retry queues.",
        "Completely unrelated work history.",
    ),
    EvaluationPair(
        "EX-11",
        "experience",
        "unrelated",
        "Coordinated corporate travel bookings and executive calendar scheduling.",
        "Implement secure OAuth2 authorization servers and API rate limiting.",
        "Completely unrelated work history.",
    ),
    EvaluationPair(
        "EX-12",
        "experience",
        "insufficient_evidence",
        "",
        "Must have experience delivering customer-facing web applications.",
        "Missing candidate experience text.",
    ),
    # --- PROJECTS (10 pairs) ---
    EvaluationPair(
        "PR-01",
        "projects",
        "strong",
        "Built an automated job ingestion pipeline that parses PDF resumes, deduplicates entries, and stores records in Postgres.",
        "Develop document processing backends, data normalization pipelines, and persistent database storage.",
        "Clear engineering equivalence despite different nouns.",
    ),
    EvaluationPair(
        "PR-02",
        "projects",
        "strong",
        "Created a cross-platform habit tracker app with offline SQLite sync and push notifications.",
        "Ship consumer mobile software supporting local persistence, background sync, and alerts.",
        "Mobile app architecture match without sharing exact framework terms.",
    ),
    EvaluationPair(
        "PR-03",
        "projects",
        "strong",
        "Implemented role-based access control, Argon2 password hashing, and token-based session security.",
        "Own application security features including credential storage, authentication, and authorization checks.",
        "Auth/security project maps cleanly to JD responsibilities.",
    ),
    EvaluationPair(
        "PR-04",
        "projects",
        "moderate",
        "Built a real-time chat web app using WebSockets and Redis pub/sub.",
        "Work on event-driven backend systems processing asynchronous message streams with RabbitMQ.",
        "Transferable real-time/messaging concepts with different broker.",
    ),
    EvaluationPair(
        "PR-05",
        "projects",
        "moderate",
        "Trained a simple scikit-learn classifier to predict student exam scores from CSV files.",
        "Deploy production LLM inference services and GPU-backed NLP evaluation pipelines.",
        "Intro ML project vs production deep-learning/NLP infrastructure.",
    ),
    EvaluationPair(
        "PR-06",
        "projects",
        "weak",
        "Created a static personal portfolio website showcasing photography and hobbies.",
        "Build scalable financial ledger APIs with double-entry accounting and audit logs.",
        "Portfolio site vs critical backend financial system.",
    ),
    EvaluationPair(
        "PR-07",
        "projects",
        "weak",
        "Automated renaming photo files on Windows using a 20-line Python script.",
        "Build enterprise ETL data warehouse pipelines in Apache Spark and Airflow.",
        "Shared word 'automated'/'Python' but trivial script vs enterprise ETL.",
    ),
    EvaluationPair(
        "PR-08",
        "projects",
        "unrelated",
        "Designed a wooden dining table and restored antique furniture in a workshop.",
        "Develop GraphQL APIs and automated database schema migrations.",
        "Completely unrelated project.",
    ),
    EvaluationPair(
        "PR-09",
        "projects",
        "unrelated",
        "Organized a charity marathon event with 200 runners and local sponsors.",
        "Write automated browser integration tests and performance profiling tools.",
        "Completely unrelated project.",
    ),
    EvaluationPair(
        "PR-10",
        "projects",
        "insufficient_evidence",
        "Worked on several software projects during college.",
        "Responsible for backend API design and database reliability.",
        "Vague project description with no technical evidence.",
    ),
    # --- TITLE (10 pairs) ---
    EvaluationPair(
        "TI-01",
        "title",
        "strong",
        "Python Backend Engineer",
        "Server-Side Python Developer",
        "Direct role equivalence with different phrasing.",
    ),
    EvaluationPair(
        "TI-02",
        "title",
        "strong",
        "Full Stack Web Developer (Django & React)",
        "Full Stack Software Engineer",
        "Strong title alignment.",
    ),
    EvaluationPair(
        "TI-03",
        "title",
        "strong",
        "Flutter Mobile Application Developer",
        "Cross-Platform Mobile Engineer",
        "Strong mobile title alignment.",
    ),
    EvaluationPair(
        "TI-04",
        "title",
        "moderate",
        "Backend Developer",
        "Full Stack Developer",
        "Overlapping backend responsibilities, though full-stack adds frontend scope.",
    ),
    EvaluationPair(
        "TI-05",
        "title",
        "moderate",
        "Software Engineer",
        "Python Developer",
        "General title overlaps partially with language-specific role.",
    ),
    EvaluationPair(
        "TI-06",
        "title",
        "weak",
        "Backend Python Developer",
        "Embedded C++ Firmware Engineer",
        "Both are software engineering roles, but very different specialization.",
    ),
    EvaluationPair(
        "TI-07",
        "title",
        "weak",
        "Frontend UI Engineer",
        "Site Reliability Engineer (SRE)",
        "Both in tech, but distinct career tracks.",
    ),
    EvaluationPair(
        "TI-08",
        "title",
        "unrelated",
        "Python Backend Developer",
        "Graphic Print Designer",
        "Unrelated job titles.",
    ),
    EvaluationPair(
        "TI-09",
        "title",
        "unrelated",
        "Flutter Mobile Developer",
        "Registered Nurse",
        "Unrelated job titles.",
    ),
    EvaluationPair(
        "TI-10",
        "title",
        "insufficient_evidence",
        "Intern",
        "Engineer",
        "Both titles are too generic to determine functional compatibility.",
    ),
)
