# ETA Search Agent (hosted)

A web app that runs the ETA Search Agent live. A visitor picks a state and processes, and the agent searches the web, rules out
owned or oversized shops, scores the rest, and has a second agent re-open the page behind every rule-out.
It reads only. It never contacts anyone.

Claude does the reading (web search through the Anthropic API). `eta.py`, the same engine as the course project, does every
decision: row validation, rule-out rules, score, cutoff, call caps, blocked sites, the checker gate, and the outreach-draft checker.
`buybox.json` is the goal. Every search and verdict is logged by the engine under `data/runs/`.

## Deploy on Render (about 10 minutes)

1. Create a new GitHub repository and upload everything in this folder (Add file > Upload files; keep the `static`, `templates`
   and `data` folders). Do not upload any file containing your API key. There is none in this folder.
2. In Render: New > Web Service > connect that repository. Render reads `render.yaml`. If it asks, use
   Build command `pip install -r requirements.txt` and Start command `gunicorn app:app --workers 1 --threads 8 --timeout 600`.
3. Under Environment, add `ANTHROPIC_API_KEY` (your key). Optional: `ACCESS_CODE` (a word graders must type to start a run),
   `MAX_COMPANIES` (default 6), `MODEL` (default claude-sonnet-5-5).
4. Deploy. Open the `onrender.com` link. The first load after idle can take about 30 seconds on the free plan.
5. In the Anthropic Console, make sure web search is enabled for your organization (Settings > Privacy or Tools). The agent cannot search without it.
6. Put a spend limit on the API key. One run of 4 companies uses roughly 10 to 25 searches plus model calls, a small number of dollars at most.

## Limits worth stating

- Free Render instances sleep when idle and lose files on redeploy, so the agent's memory across runs resets then.
- One run at a time, and a per-hour cap, to protect the API budget.
- The agent can only find what public pages say. Many small private shops publish little, so "unknown" is common and correct.
- Searches are capped by the engine's limits (`buybox.json`) through the search tool's own use limit. The checker's page fetches are
  gated by the engine itself and may open only a link already cited in the row.
