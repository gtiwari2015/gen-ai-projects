# Deep Agent PoC (LangChain)

This project is a practical Deep Agent proof-of-concept for a high-value scenario:

**Scenario:** E-commerce support escalation for refunds, defective products, and delayed shipping.

## Why this is a good Deep Agent scenario

- Needs planning across multiple steps.
- Requires policy-aware decisions.
- Benefits from specialist delegation.
- Produces both internal decisioning and customer-facing output.

## Agent design

- **Orchestrator agent**
  - Understands issue and coordinates resolution.
  - Triggers specialist delegation for complex cases.
- **Sub-agent 1: policy-specialist**
  - Interprets refund and compensation rules.
- **Sub-agent 2: logistics-specialist**
  - Diagnoses shipping and fulfillment issues and proposes actionable remedies.
- **Sub-agent 3: customer-comms-specialist**
  - Rewrites resolution in customer-friendly tone.
- **Custom tools**
  - Customer and order lookup
  - Refund estimator
  - Shipping resolution suggestion
  - Specialist memory read/write (persistent notes)
- **Knowledge files**
  - `knowledge/refund-policy.md`
  - `knowledge/shipping-playbook.md`

## Multi-agent behavior

- For complex tickets, orchestrator requests analysis from policy and logistics specialists.
- These specialist analyses are intended to be used together before final decisioning.
- Customer communications specialist converts internal decision into final user-facing response.
- Each specialist can persist short notes into `knowledge/memory/` for continuity.

## Multi-agent flow diagram

```mermaid
flowchart TD
  U[Customer support ticket] --> O[Orchestrator Agent]

  O --> T[Shared tools\ncustomer lookup, order snapshot, refund estimator, shipping suggestion]
  O --> P[Policy Specialist]
  O --> L[Logistics Specialist]

  P --> MP[(policy-specialist memory)]
  L --> ML[(logistics-specialist memory)]
  O --> MO[(orchestrator memory)]

  P --> D[Decision merge inside Orchestrator]
  L --> D
  D --> C[Customer Comms Specialist]
  C --> MC[(customer-comms-specialist memory)]
  C --> R[Final customer-facing resolution]
```

  ## Multi-agent sequence diagram

  ```mermaid
  sequenceDiagram
    autonumber
    actor Customer
    participant O as Orchestrator Agent
    participant T as Shared Tools
    participant P as Policy Specialist
    participant L as Logistics Specialist
    participant C as Customer Comms Specialist
    participant M as Specialist Memory Files

    Customer->>O: Submit support ticket
    O->>T: Lookup customer and order facts
    T-->>O: Structured ticket context

    par Specialist analysis
      O->>P: Request policy decision
      P->>T: Run refund/compensation checks
      T-->>P: Policy-relevant facts
      P->>M: Save policy memory note
      M-->>P: Note persisted
      P-->>O: Policy recommendation
    and Specialist analysis
      O->>L: Request fulfillment remedy
      L->>T: Run shipping resolution checks
      T-->>L: Fulfillment facts
      L->>M: Save logistics memory note
      M-->>L: Note persisted
      L-->>O: Logistics recommendation
    end

    O->>M: Save orchestrator memory note
    O->>C: Draft customer-safe response
    C->>M: Save communication memory note
    C-->>O: Customer-facing message
    O-->>Customer: Final resolution
  ```

## Memory architecture

- **Framework memory (`AGENTS.md`)**
  - Passed via `memory=[str(base_dir / "AGENTS.md")]` in `agent.py`.
  - Defines persistent identity, behavior rules, and guardrails for the orchestrator.
- **Operational specialist memory (`knowledge/memory/*.md`)**
  - Written and read by custom tools: `save_specialist_memory` and `get_specialist_memory`.
  - Stores short role-specific lessons from prior tickets.
- **Backend (`FilesystemBackend`)**
  - Configured as `FilesystemBackend(root_dir=str(base_dir))`.
  - Provides local, project-scoped persistence for agent file operations.
  - Keeps data and artifacts in the repository folder for traceability and demos.

## Setup

1. Create and activate a virtual environment.

PowerShell:

```powershell
uv venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
uv pip install -r requirements.txt
```

3. Configure environment:

```powershell
copy .env.example .env
```

Add your OpenAI key in `.env`:

```bash
OPENAI_API_KEY=...
MODEL_NAME=openai:gpt-4.1-mini
```

## Run

```powershell
uv run agent.py "Customer CUST-1001 with order ORD-9001 says the item is defective and wants refund today."
```

## View execution logs (which agent/tool ran and when)

- Every run now writes a JSON trace log to `logs/` by default.
- Log contains:
  - runtime callback events (`chain_start`, `tool_start`, `llm_start`, `llm_end`, etc.) with UTC timestamps
  - ordered message timeline
  - tool calls per step
  - final response text
  - status and error text (if run failed)

Run with terminal trace output:

```powershell
uv run agent.py --show-trace "Customer CUST-1002 with order ORD-9002 wants a full refund after 23 days due to changed mind."
```

Use a custom log directory:

```powershell
uv run agent.py --log-dir run-logs "Customer CUST-1001 says shipment is delayed by 6 days and requests compensation."
```

Check latest log files:

```powershell
Get-ChildItem .\logs\run-*.json | Sort-Object LastWriteTime -Descending | Select-Object -First 5 Name, LastWriteTime
```

## Example prompts to try

```text
Customer CUST-1002 with order ORD-9002 wants a full refund after 23 days due to changed mind.
```

```text
Customer CUST-1001 says shipment is delayed by 6 days and requests compensation.
```

## Next improvements

- Persist support history in a database.
- Add a human-approval step for high-value refunds.
- Add evaluation tests for policy consistency.
